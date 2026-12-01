"""Divide originais em treino/teste (ANTES de aumentar) e gera o dataset aumentado.

  dataset_bruto/<Classe>/**  (originais limpos; inclui Background/webcam/ se existir)
      -> dataset_teste/<Classe>/   ~15% dos originais, 224x224, sem aumento
      -> dataset/<Classe>/         exatamente N jpgs 224x224 a partir dos originais de treino

A divisao fica salva em dataset_bruto/split.csv: ao re-executar (ex.: apos adicionar capturas
de webcam) os originais ja atribuidos mantem o lado, so os novos sao sorteados -> sem vazamento.

Uso: python aumentar_dataset.py [--n 1200] [--seed 42] [--teste 0.15]
"""
import argparse
import csv
import random
import shutil
import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

RAIZ = Path(__file__).parent
BRUTO = RAIZ / "dataset_bruto"
CLASSES = ["Fenda", "Phillips", "Allen", "Background"]
EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
TAM = 224
BASE = 448  # resolucao de trabalho antes do recorte final


def listar(classe):
    return sorted(p for p in (BRUTO / classe).rglob("*") if p.is_file() and p.suffix.lower() in EXT)


def carregar_quadrado(p, lado):
    """Le imagem, corta o maior quadrado central e redimensiona."""
    im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((lado, lado), Image.LANCZOS)
    return np.asarray(im)[:, :, ::-1].copy()  # BGR


def salvar(img_bgr, caminho):
    cv2.imwrite(str(caminho), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])


# ------------------------------------------------------------------ aumento
def aumentar(base, rng):
    """base: BGR BASExBASE. Retorna (img 224x224, tag_luz, tag_distancia)."""
    # geometria: rotacao 0-360, zoom 0.6-1.4 (>1 = mais perto), pequeno deslocamento, reflexao nas bordas
    ang = rng.uniform(0, 360)
    esc = rng.uniform(0.6, 1.4)
    dx, dy = rng.uniform(-0.08, 0.08, 2) * BASE
    c = BASE / 2
    M = cv2.getRotationMatrix2D((c, c), ang, esc * TAM / BASE)
    M[:, 2] += (TAM / 2 - c) + np.array([dx, dy]) * TAM / BASE
    img = cv2.warpAffine(base, M, (TAM, TAM), flags=cv2.INTER_AREA if esc < 0.9 else cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT_101)
    if rng.random() < 0.5:
        img = cv2.flip(img, 1)
    if rng.random() < 0.3:
        img = cv2.flip(img, 0)
    dist = "perto" if esc >= 1.15 else ("longe" if esc <= 0.85 else "medio")

    # iluminacao
    luz = rng.choice(["escuro", "normal", "claro"], p=[0.3, 0.4, 0.3])
    f = img.astype(np.float32) / 255
    if luz == "escuro":
        gama, ganho = rng.uniform(1.3, 2.2), rng.uniform(0.5, 0.85)
    elif luz == "claro":
        gama, ganho = rng.uniform(0.7, 0.95), rng.uniform(1.0, 1.2)
    else:
        gama, ganho = rng.uniform(0.9, 1.1), rng.uniform(0.9, 1.1)
    f = np.power(np.clip(f, 0, 1), gama) * ganho
    contraste = rng.uniform(0.75, 1.3)
    f = (f - 0.5) * contraste + 0.5
    f = np.clip(f, 0, 1)
    img = (f * 255).astype(np.uint8)

    # cor: saturacao / matiz / dessaturacao
    if rng.random() < 0.5:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] *= rng.uniform(0.0, 1.0) if rng.random() < 0.3 else rng.uniform(0.7, 1.3)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-8, 8)) % 180
        img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    # desfoque (fora de foco)
    if rng.random() < 0.3:
        k = int(rng.choice([3, 5, 7]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    # ruido gaussiano
    if rng.random() < 0.4:
        ruido = rng.normal(0, rng.uniform(3, 14), img.shape)
        img = np.clip(img.astype(np.float32) + ruido, 0, 255).astype(np.uint8)
    return img, str(luz), dist


# ------------------------------------------------------------------ divisao
def dividir(teste_frac, seed):
    arq = BRUTO / "split.csv"
    atual = {}
    if arq.exists():
        with open(arq, encoding="utf-8") as f:
            atual = {r["arquivo"]: r["lado"] for r in csv.DictReader(f)}
    novo, res = {}, {c: {"treino": [], "teste": []} for c in CLASSES}
    for c in CLASSES:
        ps = listar(c)
        # sorteio estavel por arquivo; garante ao menos 1 de teste por classe se possivel
        for p in ps:
            rel = p.relative_to(BRUTO).as_posix()
            if rel in atual:
                lado = atual[rel]
            else:
                r = random.Random(seed * 1000003 + zlib.crc32(rel.encode())).random()
                lado = "teste" if r < teste_frac else "treino"
            novo[rel] = lado
            res[c][lado].append(p)
    with open(arq, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["arquivo", "lado"])
        for k, v in sorted(novo.items()):
            w.writerow([k, v])
    return res


# ------------------------------------------------------------------ principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200, help="imagens aumentadas por classe")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--teste", type=float, default=0.15)
    a = ap.parse_args()

    res = dividir(a.teste, a.seed)
    for pasta in ("dataset", "dataset_teste"):
        shutil.rmtree(RAIZ / pasta, ignore_errors=True)
    resumo = {}
    for ci, c in enumerate(CLASSES):
        treino, teste = res[c]["treino"], res[c]["teste"]
        if not treino:
            print(f"[aviso] {c}: sem originais de treino"); continue
        (RAIZ / "dataset_teste" / c).mkdir(parents=True, exist_ok=True)
        out = RAIZ / "dataset" / c
        out.mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(teste):
            salvar(carregar_quadrado(p, TAM), RAIZ / "dataset_teste" / c / f"{c.lower()}_t{i:04d}.jpg")
        rng = np.random.default_rng(a.seed + ci)
        bases = [carregar_quadrado(p, BASE) for p in treino]
        n = 0
        # 1) cada original uma vez (recorte quadrado central)
        for oid, b in enumerate(bases[:a.n]):
            salvar(cv2.resize(b, (TAM, TAM), interpolation=cv2.INTER_AREA), out / f"{c.lower()}_{oid:04d}_00_normal-medio.jpg")
            n += 1
        # 2) aumentos, em rodizio sobre os originais
        cont = [0] * len(bases)
        k = 0
        while n < a.n:
            oid = k % len(bases); k += 1
            cont[oid] += 1
            img, luz, dist = aumentar(bases[oid], rng)
            salvar(img, out / f"{c.lower()}_{oid:04d}_{cont[oid]:02d}_{luz}-{dist}.jpg")
            n += 1
        resumo[c] = (len(treino) + len(teste), n, len(teste))
        print(f"{c}: {len(treino)} treino + {len(teste)} teste originais -> {n} aumentadas")

    print("\nContagens finais")
    print(f"{'classe':<12}{'originais':>10}{'dataset':>10}{'teste':>8}")
    for c, (o, n, t) in resumo.items():
        print(f"{c:<12}{o:>10}{n:>10}{t:>8}")
    amostras(a.seed)


def amostras(seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = random.Random(seed)
    fig, ax = plt.subplots(len(CLASSES), 8, figsize=(16, 2.2 * len(CLASSES)))
    for i, c in enumerate(CLASSES):
        fs = sorted((RAIZ / "dataset" / c).glob("*.jpg"))
        sel = rng.sample(fs, min(8, len(fs))) if fs else []
        for j in range(8):
            ax[i, j].axis("off")
            if j < len(sel):
                ax[i, j].imshow(Image.open(sel[j]))
        ax[i, 0].set_title(c, loc="left", fontsize=11)
    plt.tight_layout()
    (RAIZ / "resultados").mkdir(exist_ok=True)
    plt.savefig(RAIZ / "resultados" / "amostras_dataset.png", dpi=110)
    print("amostras -> resultados/amostras_dataset.png")


if __name__ == "__main__":
    main()
