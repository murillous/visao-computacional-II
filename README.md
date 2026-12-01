# Projeto II: CNNs para Objetos Pequenos

Classificação do tipo de acionamento da cabeça de parafuso mostrado a uma webcam, usando um modelo treinado no
Google Teachable Machine (UEMA, Engenharia de Computação, Visão Computacional).

Classes: **Fenda**, **Phillips**, **Allen** (sextavado interno) e **Background** (sem parafuso).

## Fluxo geral

O projeto teve duas iterações. O **v1** usou fotos de catálogo da web com o parafuso inteiro (artefatos em `v1/`);
funcionou nas imagens da web, mas ao vivo classificou quase tudo como Phillips, e no teste real de vista de topo
obteve 71,03%. O **v2 (modelo final)** usa somente a **vista de topo da cabeça do parafuso**, recortada rente a ela,
e atingiu 93,46% no mesmo teste (107 imagens reais).

Pipeline do v2:

1. `coletar_cabecas_web.py` baixa fotos de cabeças de parafuso (ddgs/DuckDuckGo, Openverse e Wikimedia Commons),
   detecta a cabeça com `cv2.HoughCircles` e recorta; `qc_finalizar_cabecas.py` consolida a triagem visual.
   Os recortes aprovados ficam em `dataset_v2_bruto/<Classe>/web/` e a divisão treino/teste (por imagem de origem,
   semente 42) em `dataset_v2_bruto/split_web.csv`. O teste (`dataset_teste/`) tem só imagens reais.
2. `gerar_sinteticos.py` renderiza imagens sintéticas de vista de topo (600 por classe de parafuso, semente 0) com
   NumPy/OpenCV, com variação de material, luz, fundo e efeitos de câmera.
3. `montar_dataset_v2.py` monta `dataset/<Classe>/` com 1200 imagens por classe: sintéticas + reais originais +
   aumentos gerados somente de recortes reais (Background: reais + aumentos).
4. As pastas são enviadas ao Teachable Machine (treino de 20 épocas, lote 16, taxa 0,001) e o modelo é exportado
   para `model/`.
5. `classificar_webcam.py` classifica ao vivo e grava o vídeo; `avaliar_modelo.py` mede o desempenho em `dataset_teste/`.

Fluxo do v1 (histórico): `coletar_imagens_web.py` e `aumentar_dataset.py` (50 épocas); `capturar_dataset.py`
grava imagens da webcam em `dataset/<Classe>/` e também pode ser usado para complementar o v2.

## Estrutura de pastas

O repositório traz o código, o modelo final (`model/`), as figuras de métricas e as capturas usadas no relatório.
As pastas de imagens (`dataset/`, `dataset_teste/`, `dataset_v2_bruto/`, `v1/`) e o vídeo não estão no
repositório por causa do tamanho. **O dataset final de treino (`dataset/`, 1200 imagens por classe) e o vídeo
do teste ao vivo estão no Google Drive:** https://drive.google.com/drive/folders/1rmvmRaIJthZ4zIRQh7WFiNDIxKpycn5j?usp=sharing

```
dataset/            imagens de treino, uma subpasta por classe (gerada pelo capturar_dataset.py)
dataset_teste/      imagens de teste, mesma organização, NÃO usadas no treino
model/              keras_model.h5 ou model_unquant.tflite + labels.txt (exportados do Teachable Machine)
resultados/         figuras do v2, resultados/v2 e resultados/v1_no_teste_v2 (matriz_confusao.png, metricas.json), capturas e vídeo
v1/                 artefatos do experimento 1 (modelo, resultados e figuras)
dataset_v2_bruto/   recortes reais da web, sintéticos e listas de triagem do v2
modelo_tm.py        carregamento e pré-processamento compartilhados
capturar_dataset.py
classificar_webcam.py
avaliar_modelo.py
```

## 1. Ambiente

Python 3.13 (TensorFlow só suporta 3.13 a partir da versão 2.20).

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Se só for usar o modelo `.tflite`, basta remover `tensorflow` e `tf_keras` do `requirements.txt`
(o `ai-edge-litert` roda o modelo).

## 2. Capturar o dataset (mínimo de 1000 amostras por classe)

```powershell
python capturar_dataset.py --camera 0 --condicao luz_forte_perto
```

Teclas: `1`-`4` escolhem a classe, `ESPAÇO` liga/desliga a rajada, `s` tira uma foto, `q` sai.
O quadrado desenhado na tela é exatamente a área salva (224x224). Ao reiniciar, o script conta os arquivos
existentes e continua de onde parou.

Opções: `--out dataset`, `--alvo 1000`, `--intervalo 150` (ms entre fotos da rajada), `--tamanho 224`.

**Variedade é o que faz o modelo funcionar.** Sugestão: cerca de 350 imagens por classe em cada uma de 3 condições,
trocando `--condicao` a cada sessão:

| Condição | Exemplo de `--condicao` |
|---|---|
| Luz forte, parafuso perto | `luz_forte_perto` |
| Luz fraca ou lateral, distância média | `luz_fraca_media` |
| Luz ambiente, parafuso longe | `luz_normal_longe` |

Dentro de cada sessão, gire o parafuso, mude o ângulo, o fundo e o tipo/tamanho dos parafusos. Para
**Background**, filme a bancada vazia, mãos, ferramentas e fundos variados.

Reserve também algumas dezenas de imagens por classe para teste: capture em outra sessão (outra pasta, por exemplo
`--out dataset_teste`) e **não** envie essas ao Teachable Machine.

## 3. Treinar no Teachable Machine

1. Acesse <https://teachablemachine.withgoogle.com/>, *Projeto de imagem*, *Modelo de imagem padrão*.
2. Crie 4 classes com os nomes **Fenda**, **Phillips**, **Allen**, **Background** (iguais aos das pastas).
3. Em cada classe, clique em *Upload*, escolha *Escolher imagens do seu arquivo* e selecione todos os arquivos de
   `dataset/<Classe>/`.
4. Em *Avançado*, mantenha os padrões: **Epochs 50**, **Batch size 16**, **Learning rate 0.001**.
5. Clique em *Treinar modelo* e mantenha a aba aberta até terminar. Teste no preview com a webcam.

## 4. Exportar o modelo

*Exportar modelo*, aba **Tensorflow**:

- **Keras** (`.h5`): baixe e extraia `keras_model.h5` e `labels.txt` em `model/`. Preferido pelos scripts; ou
- **TensorFlow Lite**, *Floating point*: extraia `model_unquant.tflite` e `labels.txt` em `model/`.

Se houver os dois, o `.h5` é usado. O `.h5` do Teachable Machine falha em versões novas do Keras por causa do
argumento `groups` em `DepthwiseConv2D`; o `modelo_tm.py` já contorna isso.

## 5. Classificação ao vivo e vídeo

```powershell
python classificar_webcam.py --camera 0 --zoom 3 --suavizacao 5 --limiar 0.6 --gravar resultados/video_resultado.mp4
```

Usando o celular como câmera (app IP Webcam no Android; celular e PC no mesmo roteador), passe a URL
mostrada pelo app com `/video` no final:

```powershell
python classificar_webcam.py --camera http://192.168.1.X:8080/video --zoom 5 --suavizacao 3 --gravar resultados/video_v2.mp4
```

Apps que criam uma webcam virtual (DroidCam, Iriun, câmera conectada do Windows 11) funcionam com `--camera 1`.

**Zoom digital (`--zoom`, teclas `+` e `-`).** O parafuso é pequeno; com o quadro inteiro, ele ocupa poucos
pixels da entrada 224x224 e o modelo responde Background. O zoom entrega ao modelo só o quadrado amarelo
central (1/zoom do lado). A miniatura "visao do modelo" no canto mostra exatamente o que o modelo recebe:
use-a para conferir o foco. Deixe o celular a uns 15 a 20 cm (mais perto ele não foca) e compense com o zoom.

`--ignorar Background` descarta essa classe e renormaliza as outras, sem retreinar (também aceito por
`avaliar_modelo.py`). A leitura da câmera roda numa thread que guarda só o quadro mais recente, então o fluxo
do celular não acumula atraso.

Ao sair (tecla `q`), se o `ffmpeg` estiver no PATH, o script gera automaticamente
`resultados/video_resultado_final.mp4`: recodificado em H.264 (menor e compatível
com qualquer player) e com a velocidade corrigida pelo FPS real de inferência.
Esse é o arquivo para entregar. Use `--sem-ffmpeg` para pular essa etapa.

Mostra classe e confiança, gráfico de barras das 4 probabilidades, FPS e suavização por média móvel. Abaixo do
`--limiar` aparece "Incerto". Teclas: `q` sai, `p` salva uma captura em `resultados/`.

Para o vídeo da entrega, mostre cada tipo de parafuso sob luz forte, luz fraca, perto e longe, além do fundo vazio.

## 6. Avaliação offline

Organize as imagens de teste como `dataset_teste/<Classe>/*.jpg` e rode:

```powershell
python avaliar_modelo.py --teste dataset_teste --condicao
```

Gera em `resultados/`: `matriz_confusao.png`, `metricas.json` e `relatorio_classificacao.txt`
(acurácia, precisão, revocação e F1 por classe). Com `--condicao`, inclui a acurácia por etiqueta de condição
lida do nome do arquivo (por exemplo `..._luz_forte_perto.jpg`).

## 7. Avaliação do teste ao vivo (vídeo)

`resultados/v2_ao_vivo/anotacoes_video.csv` tem um quadro do vídeo a cada 2 s, com a classe real (atribuída
por inspeção visual do quadrado de recorte; `Transicao` quando o parafuso entrava ou saía dele, excluído das
métricas) e o rótulo exibido. Para gerar métricas, matriz de confusão e figuras do relatório:

```powershell
python avaliar_video_ao_vivo.py --video resultados/video_v2_final.mp4
```

Resultado do v2: 73 de 81 quadros (90,1%); 30 de 36 quadros com parafuso (83,3%).

## Entregáveis

- Pasta `dataset/` com as imagens.
- Códigos `.py`.
- Vídeo gravado com os resultados.
- Relatório: `Relatorio_Projeto_II.docx`.
