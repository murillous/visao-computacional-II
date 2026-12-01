"""Folhas de contato para triagem visual dos originais.

  python folhas_contato.py folhas Phillips          # gera dataset_bruto/_contact_sheets/Phillips_NN.png + indice
  python folhas_contato.py remover Phillips 3 7 10-15   # apaga por indice (do indice gerado) e registra em removidos.txt
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

BRUTO = Path(__file__).parent / "dataset_bruto"
SAIDA = BRUTO / "_contact_sheets"
COLS, LINS, T = 8, 6, 160
EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def listar(classe):
    return sorted(p for p in (BRUTO / classe).rglob("*") if p.is_file() and p.suffix.lower() in EXT)


def folhas(classe):
    SAIDA.mkdir(exist_ok=True)
    arqs = listar(classe)
    (SAIDA / f"{classe}_indice.txt").write_text(
        "\n".join(f"{i}\t{p.relative_to(BRUTO).as_posix()}" for i, p in enumerate(arqs)), encoding="utf-8")
    por = COLS * LINS
    for f, ini in enumerate(range(0, len(arqs), por)):
        folha = Image.new("RGB", (COLS * T, LINS * T), "white")
        d = ImageDraw.Draw(folha)
        for k, p in enumerate(arqs[ini:ini + por]):
            try:
                im = Image.open(p).convert("RGB")
                w, h = im.size; s = min(w, h)
                im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((T - 4, T - 4))
            except Exception:
                im = Image.new("RGB", (T - 4, T - 4), "gray")
            x, y = (k % COLS) * T, (k // COLS) * T
            folha.paste(im, (x + 2, y + 2))
            d.rectangle([x + 2, y + 2, x + 40, y + 16], fill="yellow")
            d.text((x + 4, y + 3), str(ini + k), fill="black")
        folha.save(SAIDA / f"{classe}_{f:02d}.png")
    print(classe, len(arqs), "imagens,", f + 1, "folhas")


def remover(classe, idxs, motivo=""):
    ind = {int(l.split("\t")[0]): l.split("\t")[1] for l in (SAIDA / f"{classe}_indice.txt").read_text(encoding="utf-8").splitlines()}
    sel = set()
    for a in idxs:
        if "-" in a:
            i, j = a.split("-"); sel.update(range(int(i), int(j) + 1))
        else:
            sel.add(int(a))
    with open(BRUTO / "removidos.txt", "a", encoding="utf-8") as log:
        for i in sorted(sel):
            p = BRUTO / ind[i]
            if p.exists():
                p.unlink(); log.write(f"{ind[i]}\t{classe}\ttriagem visual\n")
    print("removidas", len(sel))


if __name__ == "__main__":
    if sys.argv[1] == "folhas":
        folhas(sys.argv[2])
    else:
        remover(sys.argv[2], sys.argv[3:])
