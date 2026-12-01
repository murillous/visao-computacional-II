"""Aplica o QC visual: mantem so os crops aprovados (listas _keep_*.txt, _keep_r3.txt, _keep_manual.txt),
move crops para a classe correta quando a imagem veio de outra query, e apaga o resto (log em removidos_web.txt)."""
import csv, shutil
from pathlib import Path
V = Path(__file__).parent / "dataset_v2_bruto"
CL = {"F": "Fenda", "P": "Phillips", "A": "Allen"}
keep = {c: set() for c in ("Fenda", "Phillips", "Allen")}  # nome -> pasta de origem
origem = {}
for c in keep:
    idx = {}
    for l in (V / "_contact_sheets" / f"rev_{c}_indice.txt").read_text(encoding="utf-8").splitlines():
        s, i, n = l.split("\t"); idx[(int(s), int(i))] = n
    for l in (V / f"_keep_{c}.txt").read_text().splitlines():
        if ":" not in l: continue
        s, r = l.split(":")
        for x in r.split():
            n = idx[(int(s), int(x))]; keep[c].add(n); origem[(c, n)] = c
for l in (V / "_keep_r3.txt").read_text().splitlines():  # "Fenda 00 F: 5 13 | P: 1 2"
    pasta, s, resto = l.split(" ", 2)
    idx = {}
    for t in (V / "_contact_sheets" / f"r3_{pasta}_indice.txt").read_text(encoding="utf-8").splitlines():
        a, b, n = t.split("\t"); idx[(int(a), int(b))] = n
    for parte in resto.split("|"):
        k, nums = parte.split(":")
        for x in nums.split():
            n = idx[(int(s), int(x))]; keep[CL[k.strip()]].add(n); origem[(CL[k.strip()], n)] = pasta
for l in (V / "_keep_manual.txt").read_text().splitlines():
    c, n = l.split(); keep[c].add(n); origem[(c, n)] = c
# mover entre classes
for (c, n), p in list(origem.items()):
    if p != c and (V / p / "web" / n).exists():
        shutil.copy(V / p / "web" / n, V / c / "web" / n)
rows = list(csv.reader((V / "crops_fontes.csv").open(encoding="utf-8")))
new = [rows[0]]
for r in rows[1:]:
    nome = r[0].split("/")[-1]
    dono = [c for c in keep if nome in keep[c]]
    if dono: r[0] = f"{dono[0]}/web/{nome}"; new.append(r)
csv.writer((V / "crops_fontes.csv").open("w", newline="", encoding="utf-8")).writerows(new)
with open(V / "removidos_web.txt", "a", encoding="utf-8") as log:
    log.write("# --- finalizacao: todo crop nao aprovado nas folhas (ou nunca ranqueado entre os candidatos revisados) foi apagado ---\n")
    for c in keep:
        for f in sorted((V / c / "web").glob("*.jpg")):
            if f.name not in keep[c]:
                f.unlink(); log.write(f"{c}/web/{f.name}\tnao aprovado no QC visual\n")
for c in keep:
    print(c, len(list((V / c / "web").glob("*.jpg"))))
