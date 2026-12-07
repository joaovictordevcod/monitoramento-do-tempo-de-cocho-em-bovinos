# Monitoramento do tempo de cocho em bovinos

Trabalho final da disciplina de **Visão Computacional**.

Aplicação que, a partir de uma câmera fixa voltada para o cocho, mede **quanto
tempo cada bovino passa no cocho** e **quanto desse tempo ele está de fato
comendo**, emitindo alertas para animais que comem menos que o lote.

## Motivação

A redução do consumo alimentar é um dos primeiros sinais de doenças em bovinos
(doenças respiratórias, acidose, problemas de casco), muitas vezes dias antes de
outros sintomas. Em confinamentos com centenas de animais, a observação manual
contínua é inviável. Uma câmera e técnicas de Visão Computacional permitem
monitorar o comportamento alimentar de forma automática e não invasiva.

## Técnicas de Visão Computacional

| Etapa | Técnica | Arquivo |
|---|---|---|
| Detecção | Subtração de fundo por **Mistura de Gaussianas (MOG2)** + morfologia matemática + contornos | `src/detector.py` |
| Detecção (comparação) | **YOLOv8** pré-treinado no COCO (classe *cow*) | `src/detector.py` |
| Rastreamento | **SORT**: Filtro de Kalman (velocidade constante) + Algoritmo Húngaro sobre IoU | `src/tracker.py` |
| Movimento | **Fluxo óptico denso de Farnebäck** | `src/flow.py` |
| Região de interesse | Polígono do cocho + interseção com a caixa do animal | `src/roi.py` |
| Lógica de negócio | Cronômetro por animal com histerese; comendo × parado | `src/feeding.py` |

## Pipeline

```
vídeo ─► detecção (MOG2/YOLO) ─► rastreamento (Kalman + Húngaro) ─► IDs
                                                                     │
           fluxo óptico (Farnebäck) ─► magnitude na região do animal ─┤
                                                                     ▼
                     região do cocho + histerese ─► estado: fora / parado / comendo
                                                                     │
                     vídeo anotado · CSV por animal · gráficos · alertas
```

1. **Detecção:** o MOG2 modela cada pixel do fundo como uma mistura de
   Gaussianas. Pixels que fogem do modelo são primeiro plano. Sombras são
   descartadas, e abertura/fechamento morfológico limpam a máscara. Os contornos
   com área mínima viram caixas. A taxa de aprendizado é baixa para que um animal
   parado no cocho não seja "absorvido" pelo fundo.
2. **Rastreamento:** o Filtro de Kalman prevê a caixa de cada animal no próximo
   frame. O Algoritmo Húngaro associa detecções às previsões maximizando o IoU.
   As trilhas só são confirmadas após `min_hits` frames e são removidas após
   `max_age` frames sem detecção.
3. **Entrada no cocho:** o animal entra no cocho quando a fração da caixa dentro
   do polígono passa de `overlap_threshold` por `frames_entrada` frames seguidos
   (histerese). A saída funciona da mesma forma.
4. **Comendo × parado:** dentro do cocho, a magnitude média do fluxo óptico
   (com a mediana da cena subtraída, para compensar vibração da câmera) é
   suavizada numa janela. Acima de `limiar_movimento`, o animal está comendo.

## Instalação

Requer Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install ultralytics          # opcional, só para o detector YOLO
```

## Como executar

### Teste rápido com vídeo sintético

```bash
python scripts/gerar_video_sintetico.py
python -m src.main --video data/videos/sintetico.mp4 --roi data/roi_sintetico.json --debug
python -m evaluation.evaluate --gt data/ground_truth/sintetico_gt.csv \
    --pred outputs/sintetico_mog2_linha_do_tempo.csv \
    --mapa data/ground_truth/sintetico_mapa.csv
```

### Vídeo real

1. Coloque o vídeo em `data/videos/` e ajuste `video:` no `config.yaml`.
2. Desenhe o cocho (uma vez por câmera). Clique nos vértices, use Backspace para
   desfazer e Enter para confirmar:
   ```bash
   python -m src.main --selecionar-roi
   ```
3. Rode o pipeline (`q` encerra):
   ```bash
   python -m src.main                 # MOG2
   python -m src.main --detector yolo # YOLO, para comparação
   python -m src.main --debug         # mostra máscara do MOG2 e fluxo óptico
   ```

| Opção | Efeito |
|---|---|
| `--video` | Caminho do vídeo ou índice da webcam (`0`) |
| `--roi` | Arquivo JSON do polígono do cocho |
| `--detector mog2\|yolo` | Escolhe o detector |
| `--debug` | Mosaico com máscara de primeiro plano e fluxo óptico em HSV |
| `--sem-janela` | Só grava os arquivos, sem abrir janela |
| `--max-frames N` | Processa só os N primeiros frames |

Os parâmetros (limiares, histerese, tracker) ficam em [`config.yaml`](config.yaml).

## Saídas (`outputs/`)

| Arquivo | Conteúdo |
|---|---|
| `*_anotado.mp4` | Vídeo com cocho, IDs, trajetórias e cronômetro (verde = comendo, laranja = parado) |
| `*_resumo.csv` / `.png` | Tempo visível, no cocho, comendo e parado e nº de visitas por animal |
| `*_linha_do_tempo.csv` / `.png` | Intervalos de cada animal no cocho (gráfico de Gantt) |

## Avaliação

Anote manualmente um trecho do vídeo em `data/ground_truth/<nome>_gt.csv`:

```csv
animal,estado,inicio_s,fim_s
A1,comendo,3.0,12.5
A1,parado,12.5,15.0
```

Opcionalmente, assista ao vídeo anotado e associe cada animal real aos IDs do
tracker em `<nome>_mapa.csv` (`A1,3;7` significa que o animal A1 recebeu os IDs 3
e 7, ou seja, houve uma troca de ID).

O script `evaluation/evaluate.py` calcula:
- MAE do número de animais no cocho e comendo ao longo do tempo;
- erro do tempo total no cocho e comendo;
- por animal: erro absoluto de tempo, trocas de ID e acurácia do estado
  (fora / parado / comendo).

**Resultado no vídeo sintético (MOG2):** acurácia de estado de 95%, erro médio
de 0,5 s por animal e nenhuma troca de ID.

## Limitações conhecidas

- **Oclusão:** animais lado a lado no cocho podem virar um único contorno no
  MOG2. O YOLO é mais robusto nesse caso.
- **Reidentificação:** um animal que sai e volta recebe um ID novo. O sistema
  mede visitas, não a identidade de longo prazo.
- **Fundo:** mudanças bruscas de iluminação, sombras e animais presentes no
  início do vídeo prejudicam o modelo de fundo.
- **Fluxo óptico:** moscas, vento e outros animais passando atrás geram
  movimento espúrio.
- **Calibração:** os limiares dependem da câmera, da distância e da resolução.

## Melhorias futuras

- Reidentificação por brinco (OCR) ou pelo padrão de manchas (descritores
  SIFT/ORB).
- Fluxo óptico restrito à região da cabeça.
- Monitoramento contínuo com histórico diário por animal.

## Estrutura

```
├── config.yaml              # parâmetros do pipeline
├── requirements.txt
├── src/
│   ├── main.py              # aplicação (orquestra o pipeline)
│   ├── detector.py          # MOG2 e YOLO
│   ├── tracker.py           # SORT (Kalman + Húngaro)
│   ├── flow.py              # fluxo óptico de Farnebäck
│   ├── roi.py               # polígono do cocho
│   ├── feeding.py           # cronômetro, histerese e relatórios
│   └── visualize.py         # desenho no vídeo e gráficos
├── evaluation/evaluate.py   # métricas contra o ground truth
├── scripts/gerar_video_sintetico.py
├── data/
│   ├── videos/              # vídeos de entrada (não versionados)
│   └── ground_truth/        # anotações manuais
└── outputs/                 # resultados (não versionados)
```

## Bibliotecas

OpenCV (MOG2, Kalman, Farnebäck, morfologia), NumPy, SciPy
(`linear_sum_assignment`), pandas, matplotlib, PyYAML e, opcionalmente,
Ultralytics YOLOv8.

## Referências

- Zivkovic, Z. *Improved adaptive Gaussian mixture model for background subtraction*. ICPR, 2004.
- Bewley, A. et al. *Simple Online and Realtime Tracking*. ICIP, 2016.
- Farnebäck, G. *Two-frame motion estimation based on polynomial expansion*. SCIA, 2003.
- Kalman, R. E. *A new approach to linear filtering and prediction problems*. 1960.
- Kuhn, H. W. *The Hungarian method for the assignment problem*. 1955.

## Equipe

- Nome 1
- Nome 2
