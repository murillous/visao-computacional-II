"""Monta o dataset v2 (vista de topo, somente a cabeça do parafuso).

Fontes, por classe:
  - dataset_v2_bruto/<Classe>/web/        recortes reais da web (só o lado "train" de split_web.csv)
  - dataset_v2_bruto/<Classe>/sintetico/  renders sintéticos (gerar_sinteticos.py)
  - dataset_v2_bruto/webcam/<Classe>/     capturas da webcam (capturar_dataset.py), se existirem

Saída: dataset/<Classe>/ com N imagens 224x224 (padrão 1200):
  - Parafusos: todos os sintéticos (até --max-sint) + reais/webcam originais + aumentos
    gerados SOMENTE a partir das imagens reais, até completar N. Assim metade (ou mais)
    do conjunto vem de fotos reais, e não só de renders.
  - Background: originais reais + aumentos até N.

O teste (dataset_teste/) contém apenas recortes reais separados por imagem de origem
e nunca entra aqui.

Uso:
    python montar_dataset_v2.py --n 1200 --max-sint 500 --seed 42
"""
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).parent
BRUTO = RAIZ / "dataset_v2_bruto"
SAIDA = RAIZ / "dataset"
CLASSES = ["Fenda", "Phillips", "Allen", "Background"]
EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
TAM = 224


def ler(p: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    s = min(h, w)
    img = img[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
    return cv2.resize(img, (TAM, TAM), interpolation=cv2.INTER_AREA)


def salvar(img: np.ndarray, p: Path) -> None:
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(p))


def aumentar(base: np.ndarray, rng: np.random.Generator):
    """Aumento para recortes de cabeça: rotação livre, zoom moderado com borda
    replicada (evita cabeças espelhadas nas bordas), luz, cor, desfoque e ruído."""
    ang = rng.uniform(0, 360)
    esc = rng.uniform(0.85, 1.25)
    dx, dy = rng.uniform(-0.06, 0.06, 2) * TAM
    M = cv2.getRotationMatrix2D((TAM / 2, TAM / 2), ang, esc)
    M[:, 2] += (dx, dy)
    img = cv2.warpAffine(base, M, (TAM, TAM), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.5:
        img = cv2.flip(img, 1)
    dist = "perto" if esc >= 1.12 else ("longe" if esc <= 0.95 else "medio")

    luz = str(rng.choice(["escuro", "normal", "claro"], p=[0.3, 0.4, 0.3]))
    gama, ganho = {"escuro": (rng.uniform(1.3, 2.0), rng.uniform(0.5, 0.85)),
                   "claro": (rng.uniform(0.7, 0.95), rng.uniform(1.0, 1.2)),
                   "normal": (rng.uniform(0.9, 1.1), rng.uniform(0.9, 1.1))}[luz]
    f = np.power(img.astype(np.float32) / 255, gama) * ganho
    f = np.clip((f - 0.5) * rng.uniform(0.75, 1.3) + 0.5, 0, 1)
    img = (f * 255).astype(np.uint8)

    if rng.random() < 0.5:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] *= rng.uniform(0.0, 1.0) if rng.random() < 0.3 else rng.uniform(0.7, 1.3)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-8, 8)) % 180
        img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < 0.3:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    if rng.random() < 0.4:
        img = np.clip(img.astype(np.float32) + rng.normal(0, rng.uniform(3, 12), img.shape),
                      0, 255).astype(np.uint8)
    return img, luz, dist


def treino_web() -> dict[str, list[Path]]:
    lados = {}
    with open(BRUTO / "split_web.csv", encoding="utf-8") as f:
        for linha in csv.DictReader(f):
            lados[linha["crop"].replace("\\", "/")] = linha["lado"]
    saida = {c: [] for c in CLASSES}
    for c in CLASSES:
        for p in sorted((BRUTO / c / "web").glob("*")):
            if p.suffix.lower() not in EXT:
                continue
            rel = f"{c}/web/{p.name}"
            if lados.get(rel, "train") == "train":
                saida[c].append(p)
    return saida


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1200, help="imagens por classe")
    ap.add_argument("--max-sint", type=int, default=500, help="máximo de sintéticos por classe")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    web = treino_web()
    for c in CLASSES:
        destino = SAIDA / c
        destino.mkdir(parents=True, exist_ok=True)
        for p in destino.glob("*"):  # limpa a pasta (tolerante a arquivo travado no Windows)
            for _ in range(20):
                try:
                    p.unlink()
                    break
                except PermissionError:
                    import time
                    time.sleep(0.5)
        reais = list(web[c])
        reais += sorted(p for p in (BRUTO / "webcam" / c).glob("*") if p.suffix.lower() in EXT)
        sint = sorted(p for p in (BRUTO / c / "sintetico").glob("*") if p.suffix.lower() in EXT)
        if len(sint) > args.max_sint:
            sint = [sint[i] for i in sorted(rng.choice(len(sint), args.max_sint, replace=False))]

        n = 0
        for p in sint:
            shutil.copyfile(p, destino / p.name)
            n += 1
        bases = [ler(p) for p in reais]
        for i, img in enumerate(bases):
            salvar(img, destino / f"{c.lower()}_real_{i:04d}_orig.jpg")
            n += 1
        k = 0
        while n < args.n and bases:
            i = int(rng.integers(len(bases)))
            img, luz, dist = aumentar(bases[i], rng)
            salvar(img, destino / f"{c.lower()}_real_{i:04d}_aug{k:04d}_{luz}_{dist}.jpg")
            n += 1
            k += 1
        print(f"{c:<11} sinteticos={len(sint):4d} reais={len(reais):4d} aumentos={k:4d} total={n}")


if __name__ == "__main__":
    main()
