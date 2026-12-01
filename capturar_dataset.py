"""Captura de dataset pela webcam para o Teachable Machine.

Teclas:
  1-4      escolhe a classe (Fenda, Phillips, Allen, Background)
  ESPAÇO   liga/desliga captura contínua (rajada)
  s        captura uma foto única
  q / ESC  sai

As imagens são salvas em <out>/<Classe>/<classe>_<timestamp>_<n>[_<condicao>].jpg
(recorte quadrado central, redimensionado para --tamanho).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

CLASSES = ["Fenda", "Phillips", "Allen", "Background"]
CORES = {0: (0, 165, 255), 1: (255, 128, 0), 2: (0, 200, 0), 3: (180, 180, 180)}
EXTENSOES = {".jpg", ".jpeg", ".png"}


def ler_argumentos() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Captura o dataset de cabeças de parafuso pela webcam.")
    p.add_argument("--camera", default="0",
                   help="índice da câmera (padrão: 0) ou URL de stream, ex.: "
                        "http://192.168.0.10:8080/video (app IP Webcam no celular)")
    p.add_argument("--out", type=Path, default=Path("dataset"), help="pasta de saída (padrão: dataset)")
    p.add_argument("--alvo", type=int, default=1000, help="amostras por classe (padrão: 1000)")
    p.add_argument("--intervalo", type=int, default=150,
                   help="intervalo entre fotos da rajada, em ms (padrão: 150)")
    p.add_argument("--tamanho", type=int, default=224, help="lado da imagem salva em px (padrão: 224)")
    p.add_argument("--condicao", default="",
                   help="etiqueta da condição, ex.: luz_forte, perto (vai no nome do arquivo)")
    return p.parse_args()


def contar_existentes(pasta_base: Path) -> list[int]:
    contagens = []
    for nome in CLASSES:
        pasta = pasta_base / nome
        pasta.mkdir(parents=True, exist_ok=True)
        contagens.append(sum(1 for f in pasta.iterdir() if f.suffix.lower() in EXTENSOES))
    return contagens


def recorte_central(frame):
    altura, largura = frame.shape[:2]
    lado = min(altura, largura)
    y0, x0 = (altura - lado) // 2, (largura - lado) // 2
    return frame[y0:y0 + lado, x0:x0 + lado]


def salvar(frame, classe_idx: int, args, contagens: list[int], sequencia: int) -> None:
    quadrado = recorte_central(frame)
    img = cv2.resize(quadrado, (args.tamanho, args.tamanho), interpolation=cv2.INTER_AREA)
    nome_classe = CLASSES[classe_idx]
    carimbo = time.strftime("%Y%m%d-%H%M%S")
    sufixo = f"_{args.condicao}" if args.condicao else ""
    arquivo = args.out / nome_classe / f"{nome_classe.lower()}_{carimbo}_{sequencia:05d}{sufixo}.jpg"
    if cv2.imwrite(str(arquivo), img, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        contagens[classe_idx] += 1
    else:
        print(f"[ERRO] Falha ao gravar {arquivo}", file=sys.stderr)


def desenhar_interface(frame, classe_idx, contagens, alvo, capturando, condicao):
    saida = frame.copy()
    altura, largura = saida.shape[:2]
    lado = min(altura, largura)
    x0, y0 = (largura - lado) // 2, (altura - lado) // 2
    cor = CORES[classe_idx]

    # Guia do recorte (a imagem salva é exatamente esta área)
    cv2.rectangle(saida, (x0, y0), (x0 + lado, y0 + lado), cor, 2)

    # Painel superior
    cv2.rectangle(saida, (0, 0), (largura, 34), (0, 0, 0), -1)
    estado = "GRAVANDO" if capturando else "PAUSADO"
    texto = f"Classe: {CLASSES[classe_idx]}  |  {estado}"
    if condicao:
        texto += f"  |  cond: {condicao}"
    cv2.putText(saida, texto, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (0, 0, 255) if capturando else cor, 2, cv2.LINE_AA)

    # Contagens por classe
    for i, nome in enumerate(CLASSES):
        y = 60 + i * 24
        marca = ">" if i == classe_idx else " "
        feito = contagens[i] >= alvo
        rotulo = f"{marca}[{i + 1}] {nome}: {contagens[i]}/{alvo}"
        cv2.putText(saida, rotulo, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 0) if feito else (255, 255, 255), 1, cv2.LINE_AA)

    # Painel de comandos (canto superior direito)
    comandos = [
        "COMANDOS",
        "1  Fenda",
        "2  Phillips",
        "3  Allen",
        "4  Background",
        "ESPACO  liga/desliga rajada",
        "S  tira 1 foto",
        "Q/ESC  sair",
    ]
    larg_painel = 250
    px0 = largura - larg_painel - 8
    cv2.rectangle(saida, (px0, 42), (largura - 8, 42 + 22 * len(comandos) + 8), (0, 0, 0), -1)
    for i, linha in enumerate(comandos):
        cv2.putText(saida, linha, (px0 + 8, 62 + i * 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55 if i == 0 else 0.5, (0, 255, 255) if i == 0 else (255, 255, 255),
                    2 if i == 0 else 1, cv2.LINE_AA)

    # Rodapé
    cv2.rectangle(saida, (0, altura - 30), (largura, altura), (0, 0, 0), -1)
    cv2.putText(saida, "Dica: varie luz, distancia, angulo e fundo!", (10, altura - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    return saida


def main() -> int:
    args = ler_argumentos()
    contagens = contar_existentes(args.out)
    print("Contagem inicial:", ", ".join(f"{c}={n}" for c, n in zip(CLASSES, contagens)))

    if args.camera.isdigit():
        cap = cv2.VideoCapture(int(args.camera),
                               cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    else:  # URL de stream (ex.: celular com app IP Webcam)
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERRO] Não foi possível abrir a câmera {args.camera}. "
              "Verifique a conexão ou tente outro índice com --camera.", file=sys.stderr)
        return 1

    classe_idx = 0
    capturando = False
    ultimo = 0.0
    sequencia = int(time.time()) % 100000
    janela = "Captura de dataset"
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[ERRO] Falha ao ler frame da câmera.", file=sys.stderr)
                return 1

            agora = time.time()
            if capturando and (agora - ultimo) * 1000 >= args.intervalo:
                sequencia += 1
                salvar(frame, classe_idx, args, contagens, sequencia)
                ultimo = agora
                if contagens[classe_idx] >= args.alvo:
                    capturando = False
                    print(f"Alvo atingido para {CLASSES[classe_idx]} ({contagens[classe_idx]}).")

            cv2.imshow(janela, desenhar_interface(frame, classe_idx, contagens, args.alvo,
                                                  capturando, args.condicao))
            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), 27):
                break
            if tecla in (ord("1"), ord("2"), ord("3"), ord("4")):
                classe_idx = tecla - ord("1")
                capturando = False
            elif tecla == ord(" "):
                capturando = not capturando
            elif tecla == ord("s"):
                sequencia += 1
                salvar(frame, classe_idx, args, contagens, sequencia)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("Contagem final:", ", ".join(f"{c}={n}" for c, n in zip(CLASSES, contagens)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
