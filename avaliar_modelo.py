"""Avaliação offline do modelo em dataset_teste/<Classe>/*.jpg.

Gera em resultados/: matriz_confusao.png, metricas.json, relatorio_classificacao.txt.
A pasta de teste deve ser separada dos dados de treino.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from modelo_tm import ModeloTM

EXTENSOES = {".jpg", ".jpeg", ".png", ".bmp"}
# Nome padrão: <classe>_<AAAAMMDD>-<HHMMSS>_<n>[_<condicao>].jpg (ver capturar_dataset.py)
PADRAO_CONDICAO = re.compile(r"^[^_]+_\d{8}-\d{6}_\d+_(.+)$")


def ler_argumentos() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Avalia o modelo em imagens de teste.")
    p.add_argument("--modelo", type=Path, default=Path("model"), help="pasta do modelo (padrão: model)")
    p.add_argument("--ignorar", nargs="+", default=[], metavar="CLASSE",
                   help="descarta estas classes da saída do modelo e renormaliza as demais "
                        "(ex.: --ignorar Background)")
    p.add_argument("--teste", type=Path, default=Path("dataset_teste"),
                   help="pasta de teste (padrão: dataset_teste)")
    p.add_argument("--saida", type=Path, default=Path("resultados"),
                   help="pasta dos resultados (padrão: resultados)")
    p.add_argument("--condicao", action="store_true",
                   help="detalha as métricas por etiqueta de condição presente no nome do arquivo")
    return p.parse_args()


def extrair_condicao(arquivo: Path) -> str:
    m = PADRAO_CONDICAO.match(arquivo.stem)
    return m.group(1) if m else "sem_condicao"


def coletar_imagens(pasta: Path, rotulos: list[str]) -> list[tuple[Path, int]]:
    """Lista (arquivo, índice_da_classe); a pasta tem de casar com um rótulo (sem diferenciar caixa)."""
    mapa = {r.lower(): i for i, r in enumerate(rotulos)}
    itens = []
    for sub in sorted(p for p in pasta.iterdir() if p.is_dir()):
        idx = mapa.get(sub.name.lower())
        if idx is None:
            print(f"[AVISO] Pasta '{sub.name}' não corresponde a nenhum rótulo {rotulos}; ignorada.")
            continue
        itens += [(f, idx) for f in sorted(sub.iterdir()) if f.suffix.lower() in EXTENSOES]
    return itens


def salvar_matriz(matriz, rotulos, caminho: Path, acuracia: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(matriz, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(rotulos)), rotulos, rotation=30, ha="right")
    ax.set_yticks(range(len(rotulos)), rotulos)
    ax.set_xlabel("Classe prevista")
    ax.set_ylabel("Classe real")
    ax.set_title(f"Matriz de confusão (acurácia {acuracia * 100:.1f}%)")
    limite = matriz.max() / 2 if matriz.max() else 0
    for i in range(len(rotulos)):
        for j in range(len(rotulos)):
            ax.text(j, i, int(matriz[i, j]), ha="center", va="center",
                    color="white" if matriz[i, j] > limite else "black")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def main() -> int:
    args = ler_argumentos()

    if not args.teste.is_dir():
        print(f"[ERRO] Pasta de teste não encontrada: {args.teste}", file=sys.stderr)
        return 1
    try:
        modelo = ModeloTM.carregar(args.modelo, ignorar=args.ignorar)
    except (FileNotFoundError, ImportError, ValueError) as exc:
        print(f"[ERRO] {exc}", file=sys.stderr)
        return 1
    rotulos = modelo.rotulos
    print(f"Modelo: {modelo.caminho.name} | classes: {rotulos}")

    itens = coletar_imagens(args.teste, rotulos)
    if not itens:
        print(f"[ERRO] Nenhuma imagem encontrada em {args.teste}/<Classe>/", file=sys.stderr)
        return 1

    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    reais, previstos, condicoes = [], [], []
    for n, (arquivo, idx) in enumerate(itens, 1):
        imagem = cv2.imread(str(arquivo))
        if imagem is None:
            print(f"[AVISO] Não foi possível ler {arquivo}; ignorada.")
            continue
        reais.append(idx)
        previstos.append(int(np.argmax(modelo.prever(imagem))))
        condicoes.append(extrair_condicao(arquivo))
        if n % 50 == 0 or n == len(itens):
            print(f"  {n}/{len(itens)} imagens")

    labels = list(range(len(rotulos)))
    acuracia = accuracy_score(reais, previstos)
    matriz = confusion_matrix(reais, previstos, labels=labels)
    relatorio_txt = classification_report(reais, previstos, labels=labels, target_names=rotulos,
                                          zero_division=0)
    relatorio = classification_report(reais, previstos, labels=labels, target_names=rotulos,
                                      zero_division=0, output_dict=True)

    metricas = {
        "total_imagens": len(reais),
        "acuracia": acuracia,
        "por_classe": {r: relatorio[r] for r in rotulos},
        "macro_avg": relatorio["macro avg"],
        "weighted_avg": relatorio["weighted avg"],
        "matriz_confusao": {"rotulos": rotulos, "valores": matriz.tolist()},
    }

    texto = f"Acurácia: {acuracia * 100:.2f}% ({len(reais)} imagens)\n\n{relatorio_txt}\n"
    texto += f"Matriz de confusão (linhas = real, colunas = previsto):\n{matriz}\n"

    if args.condicao:
        grupos = defaultdict(lambda: ([], []))
        for r, p, c in zip(reais, previstos, condicoes):
            grupos[c][0].append(r)
            grupos[c][1].append(p)
        metricas["por_condicao"] = {}
        texto += "\nAcurácia por condição:\n"
        for cond, (r, p) in sorted(grupos.items()):
            ac = accuracy_score(r, p)
            metricas["por_condicao"][cond] = {"n": len(r), "acuracia": ac}
            texto += f"  {cond:<20} n={len(r):<5} acurácia={ac * 100:.2f}%\n"

    args.saida.mkdir(parents=True, exist_ok=True)
    salvar_matriz(matriz, rotulos, args.saida / "matriz_confusao.png", acuracia)
    (args.saida / "metricas.json").write_text(
        json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.saida / "relatorio_classificacao.txt").write_text(texto, encoding="utf-8")

    print("\n" + texto)
    print(f"Resultados salvos em {args.saida}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
