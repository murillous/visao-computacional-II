"""Coleta imagens da web (uso academico, nao comercial) e faz limpeza automatica.

Etapas:
  1) download bruto em dataset_bruto/<Classe>/<slug_da_query>/ (Bing; Google/Baidu/DuckDuckGo de reserva)
  2) limpeza: remove ilegiveis, <100px, quase-duplicatas (phash <= 5) e imagens presentes em 2 classes
  3) escreve dataset_bruto/manifesto.csv (arquivo, classe, query, url)

Uso:
  python coletar_imagens_web.py                 # baixa + limpa
  python coletar_imagens_web.py --so-limpar     # so limpeza (sem rede)
  python coletar_imagens_web.py --max-por-query 100
"""
import argparse
import csv
import json
import logging
import re
import time
import unicodedata
from pathlib import Path

import imagehash
from PIL import Image

RAIZ = Path(__file__).parent
BRUTO = RAIZ / "dataset_bruto"
MIN_LADO = 100
DIST_PHASH = 5

QUERIES = {
    "Fenda": [
        "slotted screw head", "parafuso fenda cabeça",
        "slotted machine screw close up", "slot head bolt", "slotted screw macro",
        "single slot screw head close up", "parafuso de fenda close",
    ],
    "Phillips": [
        "phillips screw head", "phillips head screw close up", "cross head screw top view",
        "parafuso philips cabeça", "phillips screw macro", "cross recess screw head close up",
        "parafuso phillips close",
        "phillips screw head top down macro", "phillips head screws close up", "rusty phillips screw head",
        "phillips pan head screw top view",
    ],
    "Allen": [
        "hex socket screw head", "allen bolt head", "socket head cap screw top view",
        "parafuso allen cabeça", "hex key screw close up", "hex socket cap screw macro",
        "parafuso sextavado interno allen close",
        "socket head screw top view hex socket", "allen screw head macro top down",
        "hex socket button head screw top view", "socket cap screws close up",
    ],
    "Background": [
        "empty wooden desk top view", "workbench surface", "office desk texture", "hand on table",
        "room wall", "keyboard on desk", "metal workshop table top view", "table surface texture",
        "cluttered desk top view", "laptop on desk",
    ],
}


def slug(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def n_imgs(pasta):
    return sum(1 for p in pasta.glob("*") if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp") )


# ---------------------------------------------------------------- download
def baixar_icrawler(motor, classe, query, max_num):
    from icrawler.builtin import BaiduImageCrawler, BingImageCrawler, GoogleImageCrawler
    from icrawler.downloader import ImageDownloader

    class Registra(ImageDownloader):
        def process_meta(self, task):
            if task.get("success") is False:
                return
            with open(Path(self.storage.root_dir) / "_urls.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"arquivo": task.get("filename"), "url": task.get("file_url")}) + "\n")

    cls = {"bing": BingImageCrawler, "google": GoogleImageCrawler, "baidu": BaiduImageCrawler}[motor]
    pasta = BRUTO / classe / f"{slug(query)}" if motor == "bing" else BRUTO / classe / f"{slug(query)}__{motor}"
    pasta.mkdir(parents=True, exist_ok=True)
    c = cls(downloader_cls=Registra, feeder_threads=1, parser_threads=1, downloader_threads=3,
            storage={"root_dir": str(pasta)}, log_level=logging.ERROR)
    try:
        c.crawl(keyword=query, max_num=max_num, min_size=(MIN_LADO, MIN_LADO), file_idx_offset="auto")
    except Exception as e:  # noqa
        print(f"  [aviso] {motor} falhou em '{query}': {e}")
    return pasta


def baixar_ddgs(classe, query, max_num):
    """Reserva: DuckDuckGo via pacote ddgs."""
    import requests
    pasta = BRUTO / classe / f"{slug(query)}__ddg"
    pasta.mkdir(parents=True, exist_ok=True)
    if n_imgs(pasta):  # ja baixado (idempotente)
        return pasta
    try:
        from ddgs import DDGS
        res = DDGS().images(query, max_results=max_num)
    except Exception as e:  # noqa
        print(f"  [aviso] ddgs falhou em '{query}': {e}")
        return pasta
    k = 0
    for r in res:
        url = r.get("image")
        try:
            resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code != 200:
                continue
            k += 1
            nome = f"{k:06d}.jpg"
            (pasta / nome).write_bytes(resp.content)
            with open(pasta / "_urls.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"arquivo": nome, "url": url}) + "\n")
        except Exception:
            pass
        time.sleep(0.2)
    return pasta


def baixar_tudo(max_por_query, minimo, sem_bing=False):
    for classe, queries in QUERIES.items():
        print(f"== {classe}")
        for q in queries:
            if sem_bing:
                break
            print(f"  bing: {q}")
            baixar_icrawler("bing", classe, q, max_por_query)
            time.sleep(1)
        if sem_bing:  # Bing devolveu muito lixo para parafusos; DuckDuckGo foi a fonte principal
            if classe != "Background":
                for q in queries:
                    print(f"  ddg: {q}")
                    baixar_ddgs(classe, q, max_por_query)
            continue
        total = sum(n_imgs(p) for p in (BRUTO / classe).glob("*") if p.is_dir() and p.name != "webcam")
        if total < minimo:
            print(f"  poucas imagens ({total} < {minimo}); usando reservas")
            for q in queries:
                baixar_ddgs(classe, q, max_por_query)
                baixar_icrawler("google", classe, q, max_por_query // 2)
                time.sleep(1)


# ---------------------------------------------------------------- limpeza
def listar(classe):
    d = BRUTO / classe
    return sorted(p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp"))


def carregar_urls(pasta):
    f = pasta / "_urls.jsonl"
    m = {}
    if f.exists():
        for l in f.read_text(encoding="utf-8").splitlines():
            try:
                j = json.loads(l)
                m[j["arquivo"]] = j["url"]
            except Exception:
                pass
    return m


def limpar():
    info = {}  # path -> (classe, query, hash)
    removidos = {"ilegivel": 0, "pequena": 0, "duplicata": 0, "entre_classes": 0}
    for classe in QUERIES:
        for p in listar(classe):
            try:
                with Image.open(p) as im:
                    im.load()
                    if min(im.size) < MIN_LADO:
                        raise ValueError("pequena")
                    h = imagehash.phash(im.convert("RGB"))
            except ValueError:
                p.unlink(); removidos["pequena"] += 1; continue
            except Exception:
                p.unlink(); removidos["ilegivel"] += 1; continue
            info[p] = (classe, h)
    # duplicatas dentro da classe (webcam nunca e removida por dedupe)
    mantidas = {c: [] for c in QUERIES}
    for p, (c, h) in info.items():
        eh_webcam = "webcam" in p.parts
        if not eh_webcam and any(h - h2 <= DIST_PHASH for _, h2 in mantidas[c]):
            p.unlink(); removidos["duplicata"] += 1
            continue
        mantidas[c].append((p, h))
    # entre classes: imagens em 2 classes -> remove todas as envolvidas
    todas = [(c, p, h) for c, l in mantidas.items() for p, h in l if "webcam" not in p.parts]
    apagar = set()
    for i, (c1, p1, h1) in enumerate(todas):
        for c2, p2, h2 in todas[i + 1:]:
            if c1 != c2 and h1 - h2 <= DIST_PHASH:
                apagar.update([p1, p2])
    for p in apagar:
        p.unlink(); removidos["entre_classes"] += 1
    print("limpeza:", removidos)
    # manifesto
    linhas = []
    for classe in QUERIES:
        for p in listar(classe):
            rel = p.relative_to(BRUTO / classe)
            query = rel.parts[0] if len(rel.parts) > 1 else ""
            url = carregar_urls(p.parent).get(p.name, "")
            linhas.append([p.relative_to(BRUTO).as_posix(), classe, query, url])
    with open(BRUTO / "manifesto.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["arquivo", "classe", "query", "url"]); w.writerows(linhas)
    for c in QUERIES:
        print(f"  {c}: {len(listar(c))} imagens apos limpeza automatica")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sem-bing", action="store_true", help="so DuckDuckGo para as classes de parafuso")
    ap.add_argument("--so-limpar", action="store_true")
    ap.add_argument("--max-por-query", type=int, default=120)
    ap.add_argument("--minimo-por-classe", type=int, default=400, help="abaixo disso usa DuckDuckGo/Google")
    a = ap.parse_args()
    BRUTO.mkdir(exist_ok=True)
    (BRUTO / "Background" / "webcam").mkdir(parents=True, exist_ok=True)
    if not a.so_limpar:
        baixar_tudo(a.max_por_query, a.minimo_por_classe, a.sem_bing)
    limpar()


if __name__ == "__main__":
    main()
