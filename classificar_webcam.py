"""Classificação em tempo real pela webcam com modelo exportado do Teachable Machine.

Teclas: q = sair | p = salvar captura de tela em resultados/
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from modelo_tm import ModeloTM


def ler_argumentos() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Classifica cabeças de parafuso em tempo real.")
    p.add_argument("--modelo", type=Path, default=Path("model"), help="pasta do modelo (padrão: model)")
    p.add_argument("--ignorar", nargs="+", default=[], metavar="CLASSE",
                   help="descarta estas classes da saída do modelo e renormaliza as demais "
                        "(ex.: --ignorar Background)")
    p.add_argument("--camera", default="0",
                   help="índice da câmera (padrão: 0) ou URL de stream, ex.: "
                        "http://192.168.0.10:8080/video (app IP Webcam no celular)")
    p.add_argument("--zoom", type=float, default=1.0,
                   help="zoom digital: o modelo vê só o quadrado central com 1/zoom do lado "
                        "(padrão: 1.0; ex.: 3 para parafusos pequenos). Ajuste ao vivo com + e -")
    p.add_argument("--suavizacao", type=int, default=5,
                   help="nº de frames da média móvel das probabilidades (padrão: 5; 1 = sem)")
    p.add_argument("--limiar", type=float, default=0.60,
                   help="confiança mínima; abaixo disso mostra 'Incerto' (padrão: 0.60)")
    p.add_argument("--gravar", type=Path, default=None, metavar="SAIDA.mp4",
                   help="grava o vídeo anotado neste arquivo")
    p.add_argument("--resultados", type=Path, default=Path("resultados"),
                   help="pasta das capturas de tela (padrão: resultados)")
    p.add_argument("--sem-ffmpeg", action="store_true",
                   help="não pós-processa o vídeo gravado com ffmpeg")
    return p.parse_args()


FPS_GRAVACAO = 20.0
ZOOM_MIN, ZOOM_MAX, ZOOM_PASSO = 1.0, 8.0, 1.25


def area_zoom(frame, zoom):
    """Retorna (x0, y0, lado) do quadrado central com 1/zoom do menor lado do frame."""
    altura, largura = frame.shape[:2]
    lado = max(16, int(min(altura, largura) / zoom))
    return (largura - lado) // 2, (altura - lado) // 2, lado


def recortar_zoom(frame, zoom):
    """Recorte central que o modelo recebe (o pré-processamento depois redimensiona para 224)."""
    x0, y0, lado = area_zoom(frame, zoom)
    return frame[y0:y0 + lado, x0:x0 + lado]


class LeitorUltimoFrame:
    """Lê a câmera numa thread e entrega sempre o frame mais recente.

    Sem isso, quando a inferência é mais lenta que a câmera, os frames se
    acumulam no buffer (principalmente em streams de celular via Wi-Fi) e a
    imagem mostrada fica cada vez mais atrasada em relação ao real.
    """

    def __init__(self, cap: cv2.VideoCapture):
        self.cap = cap
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._frame = None
        self._ok = True
        self._novo = threading.Event()
        self._parar = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._parar:
            ok, frame = self.cap.read()
            if not ok:
                self._ok = False
                self._novo.set()
                return
            self._frame = frame
            self._novo.set()

    def read(self, timeout: float = 5.0):
        """Espera um frame novo e devolve (ok, frame) com o mais recente."""
        if not self._novo.wait(timeout):
            return False, None
        self._novo.clear()
        return self._ok and self._frame is not None, self._frame

    def release(self) -> None:
        self._parar = True
        self._thread.join(timeout=1.0)
        self.cap.release()


def finalizar_video(bruto: Path, fps_real: float) -> None:
    """Recodifica o vídeo gravado em H.264 com ffmpeg, corrigindo a velocidade.

    O VideoWriter grava com FPS fixo (FPS_GRAVACAO), mas a taxa real de
    inferência costuma ser outra; sem correção o vídeo fica acelerado ou lento.
    Gera <nome>_final.mp4 (H.264, compatível com qualquer player) ao lado do bruto.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print("[AVISO] ffmpeg não encontrado no PATH; mantendo apenas o vídeo bruto.")
        return
    fator = FPS_GRAVACAO / max(fps_real, 1e-3)
    final = bruto.with_name(f"{bruto.stem}_final.mp4")
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", str(bruto),
           "-vf", f"setpts={fator:.4f}*PTS", "-r", f"{fps_real:.2f}",
           "-c:v", "libx264", "-crf", "23", "-preset", "medium",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(final)]
    print(f"Recodificando com ffmpeg (FPS real médio: {fps_real:.1f})...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"[AVISO] ffmpeg falhou: {res.stderr.strip()}", file=sys.stderr)
        return
    mb_bruto = bruto.stat().st_size / 1e6
    mb_final = final.stat().st_size / 1e6
    print(f"Vídeo final: {final} ({mb_bruto:.1f} MB -> {mb_final:.1f} MB)")


def desenhar_comandos(saida, gravando):
    """Painel com os atalhos de teclado (canto direito)."""
    altura, largura = saida.shape[:2]
    linhas = ["COMANDOS", "+/-  zoom", "P  salvar print", "H  esconder/mostrar ajuda"]
    linhas.append("Q/ESC  sair e salvar video" if gravando else "Q/ESC  sair")
    linhas += ["", "Dica: encaixe a cabeca", "do parafuso no quadrado"]
    larg = 250
    x0, y0 = largura - larg - 8, 52
    cv2.rectangle(saida, (x0, y0), (largura - 8, y0 + 22 * len(linhas) + 8), (0, 0, 0), -1)
    for i, linha in enumerate(linhas):
        cor = (0, 255, 255) if i == 0 or linha.startswith("Dica") else (255, 255, 255)
        cv2.putText(saida, linha, (x0 + 8, y0 + 20 + i * 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, cor, 2 if i == 0 else 1, cv2.LINE_AA)


def desenhar(frame, rotulos, probs, limiar, fps, gravando, ajuda=True, zoom=1.0):
    saida = frame.copy()
    altura, largura = saida.shape[:2]
    idx = int(np.argmax(probs))
    conf = float(probs[idx])
    incerto = conf < limiar
    texto = "Incerto" if incerto else rotulos[idx]
    cor = (0, 165, 255) if incerto else (0, 220, 0)

    cv2.rectangle(saida, (0, 0), (largura, 44), (0, 0, 0), -1)
    cv2.putText(saida, f"{texto} ({conf * 100:.1f}%)", (10, 31),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, cor, 2, cv2.LINE_AA)
    cv2.putText(saida, f"FPS: {fps:.1f}", (largura - 120, 31),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    if gravando:
        cv2.circle(saida, (largura - 140, 22), 6, (0, 0, 255), -1)

    # Guia do recorte usado pelo modelo
    x0, y0, lado = area_zoom(frame, zoom)
    cv2.rectangle(saida, (x0, y0), (x0 + lado, y0 + lado), (0, 255, 255), 2)
    cv2.putText(saida, f"zoom {zoom:.1f}x", (x0 + 4, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 255), 1, cv2.LINE_AA)

    # Miniatura do que o modelo vê (canto inferior direito), útil para conferir foco
    mini = min(200, altura // 3)
    vista = cv2.resize(recortar_zoom(frame, zoom), (mini, mini), interpolation=cv2.INTER_AREA)
    mx, my = largura - mini - 8, altura - mini - 8
    saida[my:my + mini, mx:mx + mini] = vista
    cv2.rectangle(saida, (mx - 1, my - 1), (mx + mini, my + mini), (0, 255, 255), 1)
    cv2.putText(saida, "visao do modelo", (mx, my - 6), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (0, 255, 255), 1, cv2.LINE_AA)

    # Gráfico de barras
    base_y = altura - 15 - 26 * len(rotulos)
    cv2.rectangle(saida, (0, base_y - 10), (260, altura), (0, 0, 0), -1)
    for i, (nome, p) in enumerate(zip(rotulos, probs)):
        y = base_y + i * 26
        cv2.putText(saida, nome[:10], (8, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(saida, (95, y), (95 + int(150 * p), y + 18),
                      (0, 220, 0) if i == idx else (150, 150, 150), -1)
        cv2.putText(saida, f"{p * 100:4.0f}%", (100, y + 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 0, 0), 1, cv2.LINE_AA)
    if ajuda:
        desenhar_comandos(saida, gravando)
    return saida


def main() -> int:
    args = ler_argumentos()

    try:
        modelo = ModeloTM.carregar(args.modelo, ignorar=args.ignorar)
    except (FileNotFoundError, ImportError, ValueError) as exc:
        print(f"[ERRO] {exc}", file=sys.stderr)
        return 1
    print(f"Modelo carregado: {modelo.caminho.name} | classes: {modelo.rotulos}")

    if args.camera.isdigit():
        fonte = int(args.camera)
        cap = cv2.VideoCapture(fonte, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    else:  # URL de stream (ex.: celular com app IP Webcam)
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERRO] Não foi possível abrir a câmera {args.camera}. "
              "Verifique a conexão ou tente outro índice com --camera.", file=sys.stderr)
        return 1

    escritor = None
    if args.gravar:
        args.gravar.parent.mkdir(parents=True, exist_ok=True)
        largura = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        altura = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        escritor = cv2.VideoWriter(str(args.gravar), cv2.VideoWriter_fourcc(*"mp4v"),
                                   FPS_GRAVACAO, (largura, altura))
        if not escritor.isOpened():
            print(f"[ERRO] Não foi possível criar o vídeo {args.gravar}.", file=sys.stderr)
            cap.release()
            return 1
        print(f"Gravando em {args.gravar}")

    leitor = LeitorUltimoFrame(cap)
    historico: deque[np.ndarray] = deque(maxlen=max(1, args.suavizacao))
    fps, anterior = 0.0, time.time()
    inicio, frames_gravados = time.time(), 0
    ajuda = True
    zoom = min(max(args.zoom, ZOOM_MIN), ZOOM_MAX)
    try:
        while True:
            ok, frame = leitor.read()
            if not ok:
                print("[ERRO] Falha ao ler frame da câmera.", file=sys.stderr)
                return 1

            historico.append(modelo.prever(recortar_zoom(frame, zoom)))
            probs = np.mean(historico, axis=0)

            agora = time.time()
            instante = 1.0 / max(agora - anterior, 1e-6)
            fps = instante if fps == 0 else 0.9 * fps + 0.1 * instante
            anterior = agora

            anotado = desenhar(frame, modelo.rotulos, probs, args.limiar, fps,
                               escritor is not None, ajuda, zoom)
            if escritor is not None:
                escritor.write(anotado)
                frames_gravados += 1
            cv2.imshow("Classificador de parafusos", anotado)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), 27):
                break
            if tecla in (ord("+"), ord("=")):
                zoom = min(zoom * ZOOM_PASSO, ZOOM_MAX)
                historico.clear()
            if tecla in (ord("-"), ord("_")):
                zoom = max(zoom / ZOOM_PASSO, ZOOM_MIN)
                historico.clear()
            if tecla == ord("h"):
                ajuda = not ajuda
            if tecla == ord("p"):
                args.resultados.mkdir(parents=True, exist_ok=True)
                arq = args.resultados / f"captura_{time.strftime('%Y%m%d-%H%M%S')}.png"
                cv2.imwrite(str(arq), anotado)
                print(f"Captura salva: {arq}")
    finally:
        leitor.release()
        if escritor is not None:
            escritor.release()
        cv2.destroyAllWindows()
    if escritor is not None and frames_gravados > 0 and not args.sem_ffmpeg:
        finalizar_video(args.gravar, frames_gravados / max(time.time() - inicio, 1e-3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
