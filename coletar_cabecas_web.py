"""Coleta v2: fotos reais de CABECAS de parafuso (vista de cima) e recorta a cabeca.

Etapas (subcomandos):
  baixar    ddgs -> dataset_v2_bruto/_raw/<Classe>/<slug_query>/ (+ dedupe phash<=5 dentro/entre classes)
  recortar  HoughCircles -> 224x224 em dataset_v2_bruto/<Classe>/web/ (+ crops_fontes.csv)
            aplica crops_manuais.csv (arquivo,x,y,w,h) quando existir
  folhas    folhas de contato numeradas em dataset_v2_bruto/_contact_sheets/
  remover   remove crops por numero:  remover <Classe> <sheet> n1 n2 ...  (loga em removidos_web.txt)
  split     split por imagem-fonte 80/20 -> split_web.csv e copia teste p/ dataset_teste/<Classe>/

Uso: python coletar_cabecas_web.py baixar [--max 60]
"""
import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import sys
import time
import unicodedata
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageDraw

RAIZ = Path(__file__).parent
V2 = RAIZ / "dataset_v2_bruto"
RAW = V2 / "_raw"
SHEETS = V2 / "_contact_sheets"
TESTE = RAIZ / "dataset_teste"
EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
DIST = 5
MIN_LADO = 120

QUERIES = {
    "Fenda": [
        "slotted screw head top view", "slotted screw head macro", "flat head slotted screw from above",
        "slot screw head close up", "parafuso fenda cabeça vista de cima", "screw head texture slotted",
        "slotted screw head isolated top", "slotted cheese head screw top view", "slotted pan head screw top down",
        "parafuso de fenda cabeça macro", "slotted screw heads pile top view", "brass slotted screw head macro",
    ],
    "Phillips": [
        "phillips screw head top view", "phillips head macro", "cross recess screw head close up",
        "parafuso phillips cabeça macro", "phillips screw head isolated top", "screw head texture phillips",
        "phillips pan head screw from above", "phillips screw heads top view pile",
        "parafuso philips cabeça vista de cima", "phillips countersunk screw head top view",
        "cross head screw head macro",
    ],
    "Allen": [
        "hex socket screw head top view", "socket head cap screw top view", "allen screw head macro",
        "internal hex screw head close up", "parafuso allen cabeça vista superior", "screw head texture hex socket",
        "hex socket screw head isolated top", "socket cap screw heads top down", "allen bolt head from above",
        "parafuso sextavado interno cabeça macro", "hex socket button head screw top view",
        "hex socket countersunk screw top view",
    ],
    "Background": [
        "brushed metal surface texture", "aluminum plate surface top view", "steel sheet texture close up",
        "metal washer top view", "hex nut top view", "round button top view sewing", "bottle cap top view",
        "rivet head macro top view", "empty smartphone screen on table top view", "hand holding smartphone",
        "plain metal surface macro", "flat washers on table", "plastic round cap top view",
        "smartphone lying on desk top view",
    ],
}


def slug(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def imgs(pasta):
    return sorted(p for p in Path(pasta).rglob("*") if p.is_file() and p.suffix.lower() in EXT)


# ------------------------------------------------------------------ baixar
def baixar_query(classe, q, maxn):
    import requests
    from ddgs import DDGS
    pasta = RAW / classe / slug(q)
    pasta.mkdir(parents=True, exist_ok=True)
    if imgs(pasta):
        return
    try:
        res = list(DDGS().images(q, max_results=maxn))
    except Exception as e:  # noqa
        print(f"  [aviso] ddgs falhou '{q}': {e}")
        return
    k = 0
    for r in res:
        url = r.get("image")
        try:
            resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code != 200 or len(resp.content) < 3000:
                continue
            k += 1
            nome = f"{k:06d}.jpg"
            (pasta / nome).write_bytes(resp.content)
            with open(pasta / "_urls.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"arquivo": nome, "url": url}) + "\n")
        except Exception:
            pass
    print(f"  {classe}/{q}: {k}/{len(res)}")


def dedupe():
    info = []
    n_bad = n_dup = n_cross = 0
    for classe in QUERIES:
        for p in imgs(RAW / classe):
            try:
                with Image.open(p) as im:
                    im.load()
                    if min(im.size) < MIN_LADO:
                        raise ValueError
                    h = imagehash.phash(im.convert("RGB"))
            except Exception:
                p.unlink(); n_bad += 1; continue
            info.append((classe, p, h))
    keep = []
    for c, p, h in info:
        if any(h - h2 <= DIST for c2, _, h2 in keep if c2 == c):
            p.unlink(); n_dup += 1
        else:
            keep.append((c, p, h))
    apagar = set()
    for i, (c1, p1, h1) in enumerate(keep):
        for c2, p2, h2 in keep[i + 1:]:
            if c1 != c2 and h1 - h2 <= DIST:
                apagar.update([p1, p2])
    for p in apagar:
        p.unlink(); n_cross += 1
    print(f"dedupe: ilegivel/pequena={n_bad} dup={n_dup} entre_classes={n_cross}")
    for classe in QUERIES:
        print(f"  {classe}: {len(imgs(RAW / classe))} brutas")



# ------------------------------------------------------------------ fontes extras (Openverse / Wikimedia Commons)
QUERIES_REAL = {  # fotos "no mundo": cabecas vistas de cima em madeira/metal/parede
    "Fenda": ["rusty slotted screw head close up", "old slotted screw in wood close up", "slotted screw head on metal surface macro",
              "slotted screw on wooden board top view", "slotted screw head weathered macro", "brass slotted screw in wood close up",
              "slotted screw head painted over close up", "wall plate slotted screw close up", "slotted screw head photo macro lens",
              "parafuso de fenda enferrujado close", "parafuso fenda na madeira close up"],
    "Phillips": ["rusty phillips screw head close up", "phillips screw in wood close up", "phillips screw head on metal surface macro",
                 "phillips screw head weathered macro", "phillips screw on wooden board top view", "phillips screw head photo macro lens",
                 "screw head close up circuit board phillips", "laptop phillips screw macro", "parafuso phillips enferrujado close",
                 "parafuso philips na madeira close up"],
    "Allen": ["hex socket screw in metal close up", "allen bolt head on machine close up", "hex socket screw head macro photo",
              "socket head cap screw installed close up", "bicycle allen bolt close up", "hex socket screw rusty close up",
              "allen screw head weathered macro", "hex socket cap screw top down photo", "parafuso allen na máquina close up",
              "hex socket set screw top view macro"],
}


QUERIES_STOCK = {  # estilo "stock photo": macro de cabecas vistas de frente
    "Fenda": ["slotted screw head macro stock photo", "slotted screw extreme close up", "rusty slotted screw head alamy",
              "slotted screw head isolated white background macro", "old slotted screw head texture", "slotted screws pile flat lay",
              "slotted screw head macro istock", "slot screw head extreme close up photo", "fenda screw head macro shutterstock",
              "slotted bolt head front view photo", "painted over slotted screw", "slotted screw head metallic macro detail"],
    "Phillips": ["phillips screw head macro stock photo", "cross recess screw head extreme close up", "rusty phillips screw head alamy",
                 "phillips screw head isolated white background macro", "old phillips screw head texture",
                 "phillips screw head macro istock", "phillips screw head extreme close up photo", "phillips screw head macro shutterstock",
                 "screw head front view photo cross", "phillips screw head metallic macro detail", "black phillips screw head macro",
                 "brass phillips screw head macro"],
    "Allen": ["hex socket screw head macro stock photo", "hex socket screw extreme close up", "hexagon socket screw head alamy",
              "allen screw head isolated white background macro", "socket cap screw head front view photo",
              "hex socket screw head macro istock", "hexagonal recess screw head extreme close up", "hex socket screw head macro shutterstock",
              "allen key screw head close up photo", "black socket head screw top macro", "stainless socket cap screw head front view",
              "hex socket screw head rusty macro"],
}


QUERIES_EXTRA = {
    "Fenda": ["slotted screw head", "slotted screw", "flathead screw", "slot screw head macro", "screw head slot top",
              "slotted bolt head", "flat head screw macro", "rusty slotted screw", "old slotted screw head"],
    "Phillips": ["phillips screw head", "phillips screw", "cross head screw", "phillips head macro", "screw head cross recess",
                 "rusty phillips screw", "phillips screw top view", "screws on wood phillips head"],
    "Allen": ["hex socket screw head", "allen screw", "socket head cap screw", "hex socket bolt", "allen key bolt head",
              "hex socket screw macro", "internal hex screw", "socket screw top view"],
    "Background": ["metal plate surface", "brushed aluminium texture", "washer", "hex nut", "button sewing", "bottle cap",
                   "rivet", "smartphone screen", "hand holding phone", "metal sheet", "steel surface texture", "coin purse buttons"],
}


def _salvar(pasta, k, url, hdr):
    import requests
    try:
        resp = requests.get(url, timeout=15, headers=hdr)
        if resp.status_code != 200 or len(resp.content) < 3000:
            return False
        nome = f"{k:06d}.jpg"
        (pasta / nome).write_bytes(resp.content)
        with open(pasta / "_urls.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"arquivo": nome, "url": url}) + "\n")
        return True
    except Exception:
        return False


def baixar_extra(classe, q, maxn=100):
    import requests
    hdr = {"User-Agent": "academic-cv-assignment/1.0 (non-commercial)"}
    # Openverse
    pasta = RAW / classe / ("ov_" + slug(q))
    if not pasta.exists():
        pasta.mkdir(parents=True)
        urls = []
        for pg in range(1, 1 + (maxn + 19) // 20):
            try:
                r = requests.get("https://api.openverse.org/v1/images/", params={"q": q, "page_size": 20, "page": pg},
                                 headers=hdr, timeout=20).json()
                urls += [x.get("thumbnail") or x["url"] for x in r.get("results", [])]
            except Exception:
                break
        k = sum(_salvar(pasta, i + 1, u, hdr) for i, u in enumerate(urls))
        print(f"  ov {classe}/{q}: {k}/{len(urls)}")
    # Wikimedia Commons
    pasta = RAW / classe / ("wc_" + slug(q))
    if not pasta.exists():
        pasta.mkdir(parents=True)
        urls = []
        try:
            r = requests.get("https://commons.wikimedia.org/w/api.php", params={
                "action": "query", "generator": "search", "gsrsearch": q + " filetype:bitmap", "gsrnamespace": 6,
                "gsrlimit": 50, "prop": "imageinfo", "iiprop": "url", "iiurlwidth": 800, "format": "json"},
                headers=hdr, timeout=20).json()
            for pg in r.get("query", {}).get("pages", {}).values():
                ii = pg.get("imageinfo", [{}])[0]
                if ii.get("thumburl"):
                    urls.append(ii["thumburl"])
        except Exception:
            pass
        k = sum(_salvar(pasta, i + 1, u, hdr) for i, u in enumerate(urls))
        print(f"  wc {classe}/{q}: {k}/{len(urls)}")

# ------------------------------------------------------------------ recorte
PARAMS = [  # (dp, minDist_frac, param1, param2, minR_frac, maxR_frac)
    (1.2, 0.5, 120, 40, 0.12, 0.5),
    (1.2, 0.5, 100, 30, 0.12, 0.5),
    (1.5, 0.5, 80, 25, 0.15, 0.5),
]


def detectar(bgr):
    h, w = bgr.shape[:2]
    s = 640 / max(h, w)
    if s < 1:
        bgr_s = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    else:
        s = 1.0
        bgr_s = bgr
    g = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2GRAY)
    g = cv2.medianBlur(g, 5)
    m = min(g.shape)
    achados = []
    for dp, md, p1, p2, rmin, rmax in PARAMS:
        c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp, max(10, md * m * 0.4), param1=p1, param2=p2,
                             minRadius=int(rmin * m), maxRadius=int(rmax * m))
        if c is not None:
            achados = [(x / s, y / s, r / s) for x, y, r in c[0]]
            break
    # remove sobrepostos, mantem os maiores, ate 4, r >= 55% do maior
    achados.sort(key=lambda t: -t[2])
    sel = []
    for x, y, r in achados:
        if sel and r < 0.55 * sel[0][2]:
            continue
        if all(np.hypot(x - a, y - b) > 0.8 * (r + rr) for a, b, rr in sel):
            sel.append((x, y, r))
        if len(sel) >= 4:
            break
    return sel


def caixa_quadrada(x, y, r, W, H, margem=0.125):
    lado = int(round(2 * r * (1 + 2 * margem)))
    lado = min(lado, W, H)
    x0 = int(round(x - lado / 2)); y0 = int(round(y - lado / 2))
    x0 = max(0, min(x0, W - lado)); y0 = max(0, min(y0, H - lado))
    return x0, y0, lado, lado


def salvar_crop(bgr, box, destino):
    x, y, w, h = box
    c = bgr[y:y + h, x:x + w]
    c = cv2.resize(c, (224, 224), interpolation=cv2.INTER_AREA if w > 224 else cv2.INTER_CUBIC)
    cv2.imwrite(str(destino), c, [cv2.IMWRITE_JPEG_QUALITY, 92])


def ler(p):
    data = np.fromfile(str(p), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def recortar():
    manuais = {}
    mf = V2 / "crops_manuais.csv"
    if mf.exists():
        for r in csv.DictReader(mf.open(encoding="utf-8")):
            manuais.setdefault(r["arquivo"], []).append(tuple(int(float(r[k])) for k in "xywh"))
    linhas = []
    for classe in QUERIES:
        if classe == "Background":
            continue
        out = V2 / classe / "web"
        out.mkdir(parents=True, exist_ok=True)
        for p in imgs(RAW / classe):
            rel = p.relative_to(V2).as_posix()
            bgr = ler(p)
            if bgr is None:
                continue
            H, W = bgr.shape[:2]
            id_src = hashlib.md5(rel.encode()).hexdigest()[:8]
            if rel in manuais:
                caixas = manuais[rel]; modo = "manual"
            else:
                caixas = [caixa_quadrada(x, y, r, W, H) for x, y, r in detectar(bgr)]; modo = "hough"
                if not caixas:
                    l = int(min(W, H) * 0.8)
                    caixas = [((W - l) // 2, (H - l) // 2, l, l)]; modo = "centro"
            for k, b in enumerate(caixas):
                nome = f"{classe.lower()}_{id_src}_{k}.jpg"
                destino = out / nome
                if destino.exists() and rel not in manuais:
                    pass
                salvar_crop(bgr, b, destino)
                linhas.append((f"{classe}/web/{nome}", rel, modo, *b))
    with open(V2 / "crops_fontes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["crop", "fonte", "modo", "x", "y", "w", "h"]); w.writerows(linhas)
    print(len(linhas), "crops")


# ------------------------------------------------------------------ background
def background(n_v1=150, n_por_query=22, seed=7):
    """Background v2: recorte central 224 de fundos v1 (dataset_bruto/Background) + negativos dificeis baixados (_raw/Background)."""
    rnd = random.Random(seed)
    out = V2 / "Background" / "web"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.jpg"):
        f.unlink()
    v1 = [p for p in imgs(RAIZ / "dataset_bruto" / "Background") if "webcam" not in p.parts]
    rnd.shuffle(v1)
    fontes = [("v1", p) for p in v1[:n_v1]]
    for q in sorted((RAW / "Background").glob("*")):
        if not q.is_dir():
            continue
        l = imgs(q)
        rnd.shuffle(l)
        fontes += [("hn", p) for p in l[:n_por_query]]
    linhas = []
    for tag, p in fontes:
        bgr = ler(p)
        if bgr is None:
            continue
        H, W = bgr.shape[:2]
        l = min(H, W)
        box = ((W - l) // 2, (H - l) // 2, l, l)
        nome = f"bg_{tag}_{hashlib.md5(str(p).encode()).hexdigest()[:8]}.jpg"
        salvar_crop(bgr, box, out / nome)
        linhas.append((f"Background/web/{nome}", p.relative_to(RAIZ).as_posix(), tag, *box))
    with open(V2 / "crops_fontes_bg.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["crop", "fonte", "modo", "x", "y", "w", "h"]); w.writerows(linhas)
    print("background:", len(linhas))


# ------------------------------------------------------------------ folhas
def folhas(classe, cols=8, rows=6, tam=160):
    SHEETS.mkdir(parents=True, exist_ok=True)
    for f in SHEETS.glob(f"{classe}_*"):
        f.unlink()
    fs = imgs(V2 / classe / "web")
    por = cols * rows
    idx = []
    for s in range(0, len(fs), por):
        sheet = Image.new("RGB", (cols * tam, rows * tam), "white")
        d = ImageDraw.Draw(sheet)
        for i, p in enumerate(fs[s:s + por]):
            im = Image.open(p).convert("RGB").resize((tam, tam))
            cx, cy = (i % cols) * tam, (i // cols) * tam
            sheet.paste(im, (cx, cy))
            d.rectangle([cx, cy, cx + 30, cy + 14], fill="black")
            d.text((cx + 2, cy + 1), str(i + 1), fill="yellow")
            idx.append(f"{s // por:02d}\t{i + 1}\t{p.name}")
        sheet.save(SHEETS / f"{classe}_{s // por:02d}.png")
    (SHEETS / f"{classe}_indice.txt").write_text("\n".join(idx), encoding="utf-8")
    print(classe, len(fs), "crops,", (len(fs) + por - 1) // por, "folhas")


def remover(classe, sheet, nums, motivo=""):
    idx = (SHEETS / f"{classe}_indice.txt").read_text(encoding="utf-8").splitlines()
    m = {(int(a), int(b)): c for a, b, c in (l.split("\t") for l in idx)}
    with open(V2 / "removidos_web.txt", "a", encoding="utf-8") as log:
        for n in nums:
            nome = m.get((int(sheet), int(n)))
            if nome and (V2 / classe / "web" / nome).exists():
                (V2 / classe / "web" / nome).unlink()
                log.write(f"{classe}/web/{nome}\tsheet {sheet} #{n}\t{motivo}\n")


# ------------------------------------------------------------------ split
def split(seed=42):
    fonte = {}
    for fn in ("crops_fontes.csv", "crops_fontes_bg.csv"):
        for r in csv.DictReader((V2 / fn).open(encoding="utf-8")):
            fonte[r["crop"]] = r["fonte"]
    rows = []
    rnd = random.Random(seed)
    for classe in QUERIES:
        arqs = imgs(V2 / classe / "web")
        grupos = {}
        for p in arqs:
            rel = f"{classe}/web/{p.name}"
            grupos.setdefault(fonte.get(rel, rel), []).append(rel)  # bg v1: cada arquivo e sua fonte
        chaves = sorted(grupos)
        rnd.shuffle(chaves)
        alvo = 0.2 * len(arqs)
        n_teste = 0
        for k in chaves:
            lado = "test" if n_teste < alvo else "train"
            if lado == "test":
                n_teste += len(grupos[k])
            for rel in grupos[k]:
                rows.append((rel, classe, k, lado))
        td = TESTE / classe
        if td.exists():
            for f in td.glob("web_*"):
                f.unlink()
        td.mkdir(parents=True, exist_ok=True)
        for rel, c, k, lado in rows:
            if c == classe and lado == "test":
                shutil.copy(V2 / rel, td / ("web_" + Path(rel).name))
    with open(V2 / "split_web.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["crop", "classe", "fonte", "lado"]); w.writerows(rows)
    for c in QUERIES:
        tr = sum(1 for r in rows if r[1] == c and r[3] == "train"); te = sum(1 for r in rows if r[1] == c and r[3] == "test")
        print(c, "train", tr, "test", te)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--max", type=int, default=60)
    a = ap.parse_args()
    if a.cmd == "baixar":
        for c, qs in QUERIES.items():
            print("==", c)
            for q in qs:
                baixar_query(c, q, a.max)
        dedupe()
    elif a.cmd == "extra":
        for c, qs in QUERIES_EXTRA.items():
            print("==", c)
            for q in qs:
                baixar_extra(c, q)
        dedupe()
    elif a.cmd == "real":
        for c, qs in QUERIES_REAL.items():
            print("==", c, flush=True)
            for q in qs:
                baixar_query(c, q, 70)
                baixar_extra(c, q, 60)
        dedupe()
    elif a.cmd == "stock":
        for c, qs in QUERIES_STOCK.items():
            print("==", c, flush=True)
            for q in qs:
                baixar_query(c, q, 70)
                baixar_extra(c, q, 60)
        dedupe()
    elif a.cmd == "background":
        background()
    elif a.cmd == "recortar":
        recortar()
    elif a.cmd == "folhas":
        for c in (a.args or QUERIES):
            folhas(c)
    elif a.cmd == "remover":
        remover(a.args[0], a.args[1], a.args[2:])
    elif a.cmd == "split":
        split()
