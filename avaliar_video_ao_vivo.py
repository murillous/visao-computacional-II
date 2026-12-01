"""Avaliação do teste ao vivo a partir do vídeo anotado gravado por classificar_webcam.py.

Lê resultados/v2_ao_vivo/anotacoes_video.csv, com um quadro amostrado a cada 2 s do vídeo:
  t_s       instante do quadro no vídeo (s)
  real      classe real, atribuída por inspeção visual do quadrado de recorte; "Transicao"
            marca quadros em que o parafuso entrava ou saía do recorte (excluídos das métricas)
  previsto  rótulo exibido pelo programa no quadro ("Incerto" quando abaixo do limiar)

Gera em resultados/v2_ao_vivo/: metricas.json, matriz_confusao.png, folha_quadros_*.jpg
(contact sheets dos quadros amostrados, para conferência) e as figuras do relatório
(fig_acertos_ao_vivo.png e fig_casos_ao_vivo.png).

Uso: python avaliar_video_ao_vivo.py [--video resultados/video_v2_final.mp4]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

PASTA = Path("resultados/v2_ao_vivo")
CLASSES = ["Fenda", "Phillips", "Allen", "Background"]
COLUNAS = CLASSES + ["Incerto"]

# Capturas de tela (tecla "p") usadas na figura de acertos: Fenda, Phillips, Allen
CAPTURAS_ACERTO = ["captura_20261201-165221.png", "captura_20261201-165209.png",
                   "captura_20261201-165250.png"]
# Quadros do vídeo usados na figura de casos (instante em s, legenda)
# a) cena sem parafuso; b) Phillips desfocado; c) Allen previsto como Fenda; d) câmera tapada
QUADROS_CASOS = [(0, "a)"), (126, "b)"), (170, "c)"), (32, "d)")]


def ler_argumentos() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Métricas e figuras do teste ao vivo.")
    p.add_argument("--video", type=Path, default=Path("resultados/video_v2_final.mp4"))
    return p.parse_args()


def ler_anotacoes() -> list[dict]:
    with open(PASTA / "anotacoes_video.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def calcular(anot: list[dict]) -> dict:
    validos = [a for a in anot if a["real"] != "Transicao"]
    matriz = np.zeros((len(CLASSES), len(COLUNAS)), dtype=int)
    for a in validos:
        matriz[CLASSES.index(a["real"]), COLUNAS.index(a["previsto"])] += 1
    acertos = int(np.trace(matriz[:, :len(CLASSES)]))
    por_classe = {}
    for i, c in enumerate(CLASSES):
        n = int(matriz[i].sum())
        prev = int(matriz[:, i].sum())
        por_classe[c] = {"n": n, "acertos": int(matriz[i, i]),
                         "revocacao": matriz[i, i] / n if n else 0.0,
                         "precisao": matriz[i, i] / prev if prev else 0.0}
    parafusos = matriz[:3]
    return {
        "quadros_amostrados": len(anot),
        "quadros_transicao_excluidos": len(anot) - len(validos),
        "quadros_avaliados": len(validos),
        "acertos": acertos,
        "acuracia": acertos / len(validos),
        "acuracia_parafusos": float(np.trace(parafusos[:, :3]) / parafusos.sum()),
        "parafusos_avaliados": int(parafusos.sum()),
        "por_classe": por_classe,
        "matriz_confusao": {"linhas": CLASSES, "colunas": COLUNAS, "valores": matriz.tolist()},
    }


def salvar_matriz(m: dict, caminho: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matriz = np.array(m["matriz_confusao"]["valores"])
    fig, ax = plt.subplots(figsize=(7, 5.2))
    im = ax.imshow(matriz, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(COLUNAS)), COLUNAS, rotation=30, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Rótulo exibido")
    ax.set_ylabel("Classe real")
    ax.set_title(f"Teste ao vivo: {m['acertos']}/{m['quadros_avaliados']} quadros "
                 f"({m['acuracia'] * 100:.1f}%)")
    limite = matriz.max() / 2
    for i in range(matriz.shape[0]):
        for j in range(matriz.shape[1]):
            ax.text(j, i, int(matriz[i, j]), ha="center", va="center",
                    color="white" if matriz[i, j] > limite else "black")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def recorte_figura(frame: np.ndarray, legenda: str | None = None) -> np.ndarray:
    """Recorte quadrado em torno do centro (onde fica o quadrado de zoom) + faixa do rótulo."""
    h, w = frame.shape[:2]
    lado = int(h * 0.62)
    x0, y0 = (w - lado) // 2, (h - lado) // 2
    corpo = cv2.resize(frame[y0:y0 + lado, x0:x0 + lado], (600, 600), interpolation=cv2.INTER_AREA)
    faixa = cv2.resize(frame[0:45, 0:400], (int(400 * 600 / 600), 45))
    topo = np.zeros((45, 600, 3), np.uint8)
    topo[:, :faixa.shape[1]] = faixa[:, :600]
    partes = [topo, corpo]
    if legenda:
        base = np.full((40, 600, 3), 255, np.uint8)
        cv2.putText(base, legenda, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1,
                    cv2.LINE_AA)
        partes.append(base)
    return np.vstack(partes)


def juntar(tiles: list[np.ndarray], colunas: int, gap: int = 12) -> np.ndarray:
    h, w = tiles[0].shape[:2]
    linhas = []
    for k in range(0, len(tiles), colunas):
        grupo = tiles[k:k + colunas]
        linha = []
        for i, t in enumerate(grupo):
            if i:
                linha.append(np.full((h, gap, 3), 255, np.uint8))
            linha.append(t)
        linhas.append(np.hstack(linha))
    saida = []
    for i, l in enumerate(linhas):
        if i:
            saida.append(np.full((gap, l.shape[1], 3), 255, np.uint8))
        saida.append(l)
    return np.vstack(saida)


def quadro_em(cap: cv2.VideoCapture, t: float) -> np.ndarray:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * cap.get(cv2.CAP_PROP_FPS))))
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"Não foi possível ler o quadro em t={t}s")
    return frame


def folhas(cap: cv2.VideoCapture, anot: list[dict]) -> None:
    tiles = []
    for a in anot:
        f = quadro_em(cap, float(a["t_s"]))
        tiles.append(recorte_figura(f, f"t={a['t_s']}s real={a['real']}"))
    tiles = [cv2.resize(t, (300, t.shape[0] // 2)) for t in tiles]
    for k in range(0, len(tiles), 24):
        grupo = tiles[k:k + 24]
        while len(grupo) % 6:
            grupo.append(np.full_like(tiles[0], 255))
        cv2.imwrite(str(PASTA / f"folha_quadros_{k // 24 + 1}.jpg"), juntar(grupo, 6, 6),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])


def main() -> int:
    args = ler_argumentos()
    anot = ler_anotacoes()
    m = calcular(anot)
    (PASTA / "metricas.json").write_text(json.dumps(m, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    salvar_matriz(m, PASTA / "matriz_confusao.png")

    capturas = [cv2.imread(str(Path("resultados") / n)) for n in CAPTURAS_ACERTO]
    cv2.imwrite(str(PASTA / "fig_acertos_ao_vivo.png"),
                juntar([recorte_figura(c) for c in capturas], 3))

    cap = cv2.VideoCapture(str(args.video))
    casos = [recorte_figura(quadro_em(cap, t), leg) for t, leg in QUADROS_CASOS]
    cv2.imwrite(str(PASTA / "fig_casos_ao_vivo.png"), juntar(casos, 2))
    folhas(cap, anot)
    cap.release()

    print(json.dumps({k: v for k, v in m.items() if k != "por_classe"}, indent=2,
                     ensure_ascii=False))
    for c, v in m["por_classe"].items():
        print(f"  {c:<11} n={v['n']:<3} acertos={v['acertos']:<3} "
              f"revocação={v['revocacao']:.2f} precisão={v['precisao']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
