"""Carregamento e pré-processamento de modelos exportados do Google Teachable Machine.

Módulo compartilhado por `classificar_webcam.py` e `avaliar_modelo.py`.

Formatos suportados (pasta `model/`):
  * keras_model.h5  (+ labels.txt)  -> preferido
  * model_unquant.tflite ou qualquer *.tflite (+ labels.txt)
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

TAMANHO_ENTRADA = 224
CLASSES_PADRAO = ["Fenda", "Phillips", "Allen", "Background"]


# --------------------------------------------------------------------------
# Rótulos e pré-processamento
# --------------------------------------------------------------------------
def carregar_rotulos(caminho: Path) -> list[str]:
    """Lê labels.txt do Teachable Machine (linhas como '0 Fenda')."""
    if not caminho.exists():
        raise FileNotFoundError(f"Arquivo de rótulos não encontrado: {caminho}")
    rotulos: list[tuple[int, str]] = []
    for pos, linha in enumerate(caminho.read_text(encoding="utf-8-sig").splitlines()):
        linha = linha.strip()
        if not linha:
            continue
        partes = linha.split(maxsplit=1)
        if len(partes) == 2 and partes[0].isdigit():
            rotulos.append((int(partes[0]), partes[1].strip()))
        else:  # linha sem índice numérico: usa a posição
            rotulos.append((pos, linha))
    rotulos.sort(key=lambda r: r[0])
    return [nome for _, nome in rotulos]


def recorte_quadrado_central(imagem_bgr: np.ndarray) -> np.ndarray:
    """Recorta o maior quadrado centralizado da imagem."""
    altura, largura = imagem_bgr.shape[:2]
    lado = min(altura, largura)
    y0 = (altura - lado) // 2
    x0 = (largura - lado) // 2
    return imagem_bgr[y0:y0 + lado, x0:x0 + lado]


def preprocessar(imagem_bgr: np.ndarray) -> np.ndarray:
    """Pré-processamento idêntico ao do Teachable Machine.

    Recorte quadrado central -> 224x224 (INTER_AREA) -> RGB -> (x/127.5) - 1.
    Retorna array float32 com shape (1, 224, 224, 3).
    """
    quadrado = recorte_quadrado_central(imagem_bgr)
    redimensionada = cv2.resize(
        quadrado, (TAMANHO_ENTRADA, TAMANHO_ENTRADA), interpolation=cv2.INTER_AREA
    )
    rgb = cv2.cvtColor(redimensionada, cv2.COLOR_BGR2RGB)
    normalizada = (rgb.astype(np.float32) / 127.5) - 1.0
    return normalizada[np.newaxis, ...]


# --------------------------------------------------------------------------
# Carregadores de backend
# --------------------------------------------------------------------------
def _carregar_keras(caminho: Path):
    """Carrega o .h5 do Teachable Machine contornando o kwarg 'groups'."""
    keras = None
    erros = []
    for nome in ("tf_keras", "tensorflow.keras"):
        try:
            if nome == "tf_keras":
                import tf_keras as keras  # type: ignore
            else:
                from tensorflow import keras  # type: ignore
            break
        except Exception as exc:  # noqa: BLE001 - qualquer falha de import
            erros.append(f"{nome}: {exc}")
    if keras is None:
        raise ImportError(
            "Não foi possível importar tf_keras nem tensorflow.keras.\n  "
            + "\n  ".join(erros)
            + "\nInstale com: pip install tensorflow tf_keras"
        )

    class DepthwiseConv2DCompat(keras.layers.DepthwiseConv2D):
        """DepthwiseConv2D que ignora o argumento 'groups' (modelos antigos do TM)."""

        def __init__(self, *args, **kwargs):
            kwargs.pop("groups", None)
            super().__init__(*args, **kwargs)

    modelo = keras.models.load_model(
        str(caminho),
        custom_objects={"DepthwiseConv2D": DepthwiseConv2DCompat},
        compile=False,
    )

    def prever(lote: np.ndarray) -> np.ndarray:
        return np.asarray(modelo(lote, training=False))[0]

    return prever


def _importar_interpretador_tflite():
    """Tenta ai_edge_litert, tflite_runtime e tensorflow.lite, nesta ordem."""
    try:
        from ai_edge_litert.interpreter import Interpreter  # type: ignore
        return Interpreter
    except Exception:  # noqa: BLE001
        pass
    try:
        from tflite_runtime.interpreter import Interpreter  # type: ignore
        return Interpreter
    except Exception:  # noqa: BLE001
        pass
    try:
        import tensorflow as tf  # type: ignore
        return tf.lite.Interpreter
    except Exception as exc:  # noqa: BLE001
        raise ImportError(
            "Nenhum runtime TFLite disponível (ai_edge_litert, tflite_runtime, tensorflow).\n"
            "Instale com: pip install ai-edge-litert   (ou tensorflow)"
        ) from exc


def _carregar_tflite(caminho: Path):
    Interpreter = _importar_interpretador_tflite()
    interp = Interpreter(model_path=str(caminho))
    interp.allocate_tensors()
    entrada = interp.get_input_details()[0]
    saida = interp.get_output_details()[0]

    def prever(lote: np.ndarray) -> np.ndarray:
        interp.set_tensor(entrada["index"], lote.astype(entrada["dtype"]))
        interp.invoke()
        return np.asarray(interp.get_tensor(saida["index"]))[0]

    return prever


# --------------------------------------------------------------------------
# Interface pública
# --------------------------------------------------------------------------
def localizar_modelo(pasta: Path) -> Path:
    """Escolhe o arquivo de modelo: keras_model.h5, senão model_unquant.tflite, senão *.tflite."""
    h5 = pasta / "keras_model.h5"
    if h5.exists():
        return h5
    tflite = pasta / "model_unquant.tflite"
    if tflite.exists():
        return tflite
    outros = sorted(pasta.glob("*.tflite"))
    if outros:
        return outros[0]
    raise FileNotFoundError(
        f"Nenhum modelo encontrado em '{pasta}'. Esperado: keras_model.h5 ou model_unquant.tflite "
        "(exporte do Teachable Machine)."
    )


class ModeloTM:
    """Modelo do Teachable Machine pronto para inferência.

    Uso:
        modelo = ModeloTM.carregar(Path("model"))
        probs = modelo.prever(frame_bgr)   # np.ndarray (n_classes,)
    """

    def __init__(self, prever, rotulos: list[str], caminho: Path,
                 ignorar: list[str] | None = None):
        self._prever = prever
        self.caminho = caminho
        ignorar_min = {n.lower() for n in (ignorar or [])}
        desconhecidas = ignorar_min - {r.lower() for r in rotulos}
        if desconhecidas:
            raise ValueError(f"Classes a ignorar não existem no modelo {rotulos}: "
                             f"{sorted(desconhecidas)}")
        # Índices das saídas mantidas; as ignoradas são descartadas e o resto renormalizado.
        self._manter = [i for i, r in enumerate(rotulos) if r.lower() not in ignorar_min]
        if len(self._manter) < 2:
            raise ValueError("É preciso manter pelo menos duas classes.")
        self.rotulos = [rotulos[i] for i in self._manter]
        self.ignoradas = [r for r in rotulos if r.lower() in ignorar_min]

    @classmethod
    def carregar(cls, pasta: Path, rotulos_path: Path | None = None,
                 ignorar: list[str] | None = None) -> "ModeloTM":
        """Carrega o modelo; `ignorar` remove classes da saída (ex.: ["Background"])."""
        pasta = Path(pasta)
        caminho = localizar_modelo(pasta)
        rotulos = carregar_rotulos(rotulos_path or pasta / "labels.txt")
        if caminho.suffix.lower() == ".h5":
            prever = _carregar_keras(caminho)
        else:
            prever = _carregar_tflite(caminho)
        return cls(prever, rotulos, caminho, ignorar)

    def prever(self, imagem_bgr: np.ndarray) -> np.ndarray:
        """Retorna as probabilidades por classe (só as mantidas, somando 1) para uma imagem BGR."""
        probs = self._prever(preprocessar(imagem_bgr)).astype(np.float64)[self._manter]
        total = probs.sum()
        return probs / total if total > 0 else np.full(len(probs), 1.0 / len(probs))
