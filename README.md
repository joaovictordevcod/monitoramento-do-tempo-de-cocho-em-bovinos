# Monitoramento do tempo de cocho em bovinos

Trabalho final da disciplina de **Visão Computacional**.

Aplicação que, a partir de uma câmera fixa voltada para o cocho, mede **quanto
tempo cada bovino passa no cocho** e **quanto desse tempo ele está de fato
comendo**, emitindo alertas para animais que comem menos que o lote. A solução
é avaliada em dados reais de um curral de vacas leiteiras, com ground truth de
identidade e de comportamento (dataset **MmCows**, NeurIPS 2024).

![Quadro do vídeo anotado: o polígono amarelo é o cocho; verde = comendo, laranja = parado no cocho, cinza = fora](docs/img/quadro_anotado.jpg)

## Motivação

A redução do consumo alimentar é um dos primeiros sinais de doenças em bovinos
(doenças respiratórias, acidose, problemas de casco), muitas vezes dias antes de
outros sintomas. Em confinamentos com centenas de animais, a observação manual
contínua é inviável. Uma câmera e técnicas de Visão Computacional permitem
monitorar o comportamento alimentar de forma automática e não invasiva.

## Técnicas de Visão Computacional

| Etapa | Técnica | Arquivo |
|---|---|---|
| Detecção (clássica) | Subtração de fundo por **Mistura de Gaussianas (MOG2)**, fundo inicial por **mediana temporal**, morfologia matemática e contornos | `src/detector.py`, `src/fonte.py` |
| Detecção (complementar) | **YOLO11s** pré-treinado no COCO (classe *cow*), sem re-treino | `src/detector.py` |
| Rastreamento | **SORT**: Filtro de Kalman (velocidade constante) + Algoritmo Húngaro sobre IoU | `src/tracker.py` |
| Movimento | **Fluxo óptico denso de Farnebäck** | `src/flow.py` |
| Região de interesse | Polígono do cocho + interseção com a caixa do animal | `src/roi.py` |
| Lógica de negócio | Cronômetro por animal com histerese; comendo × parado | `src/feeding.py` |
| Avaliação | Associação Húngara com o ground truth, matriz de confusão, curva ROC | `evaluation/` |

## Pipeline

```
fonte (vídeo / pasta / zip de imagens)
   │
   ▼
detecção (MOG2 ou YOLO) ─► rastreamento (Kalman + Húngaro) ─► IDs persistentes
                                                                   │
        fluxo óptico (Farnebäck) ─► magnitude na região do animal ─┤
                                                                   ▼
                   polígono do cocho + histerese ─► estado: fora / parado / comendo
                                                                   │
                vídeo anotado · CSV por animal e por quadro · gráficos · alertas
```

1. **Detecção.** O MOG2 modela cada pixel do fundo como uma mistura de
   Gaussianas, e os pixels que fogem do modelo são primeiro plano. Como no
   dataset real já há vacas na cena desde o primeiro quadro, o fundo inicial é
   a **mediana temporal** de 80 quadros espalhados nas 3 horas: cada pixel fica
   com o valor mais frequente, que é o piso vazio. A taxa de aprendizado é baixa
   para que uma vaca parada não seja "absorvida" pelo fundo. Em seguida, sombras
   são descartadas, abertura e fechamento morfológico limpam a máscara, e os
   contornos com área mínima viram caixas. O YOLO é usado como alternativa
   quando os animais se sobrepõem (ver resultados).
2. **Rastreamento.** O Filtro de Kalman prevê a caixa de cada animal no próximo
   quadro. O Algoritmo Húngaro associa detecções e previsões maximizando o IoU.
   As trilhas só são confirmadas após `min_hits` quadros e são removidas após
   `max_age` quadros sem detecção.
3. **Entrada no cocho.** O animal entra no cocho quando a fração da sua caixa
   dentro do polígono passa de `overlap_threshold` por `frames_entrada` quadros
   seguidos (histerese). A saída funciona da mesma forma.
4. **Comendo × parado.** Dentro do cocho, calcula-se a magnitude média do fluxo
   óptico na região do animal, subtraída da mediana da cena (compensa vibração),
   e suavizada numa janela. O limiar e o **sentido** da regra são calibrados com
   dados rotulados (ver resultados: a 1 quadro/s, comer gera *menos* movimento).

## Instalação

Requer Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
# sem GPU NVIDIA: instale antes o PyTorch só para CPU (bem menor)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Os pesos (`models/yolo11s.pt`) são baixados automaticamente na primeira execução.

## Como executar

### 1. Teste rápido com vídeo sintético (segundos)

```bash
python scripts/gerar_video_sintetico.py
python -m src.main --video data/videos/sintetico.mp4 --roi data/roi_sintetico.json --debug
python -m evaluation.evaluate --gt data/ground_truth/sintetico_gt.csv \
    --pred outputs/sintetico_mog2_linha_do_tempo.csv \
    --mapa data/ground_truth/sintetico_mapa.csv
```

### 2. Dataset real MmCows (câmera 3, 25/07, 12h–15h)

```bash
python scripts/baixar_mmcows.py                       # ~7,8 GB em data/mmcows/
python -m src.main --config configs/mmcows_cam3.yaml \
    --cache-deteccoes outputs/mmcows_cam3_yolo_deteccoes.npz
python -m evaluation.avaliar_mmcows --trilhas outputs/mmcows_cam3_yolo_trilhas.csv
```

Para a comparação com o detector clássico:

```bash
python -m src.main --config configs/mmcows_cam3.yaml --detector mog2 --debug
python -m evaluation.avaliar_mmcows --trilhas outputs/mmcows_cam3_mog2_trilhas.csv
```

As 10.800 imagens levam cerca de 1h15 com YOLO em CPU, ou ~30 min com MOG2.
Com `--cache-deteccoes`, as detecções ficam salvas e as próximas execuções (por
exemplo, para ajustar limiares ou gravar a demonstração) pulam o YOLO.
`--max-frames 1800` processa só os primeiros 30 minutos.

### Demonstração ao vivo (~1,5 min)

Depois da primeira execução com `--cache-deteccoes`, um trecho de 10 minutos
roda ao vivo na tela em cerca de 1,5 min em CPU:

```bash
python -m src.main --config configs/mmcows_cam3.yaml \
    --cache-deteccoes outputs/mmcows_cam3_yolo_deteccoes.npz \
    --inicio 4800 --max-frames 600 --debug --sem-video
```

O trecho 13h20–13h30 foi escolhido pelo ground truth: 6 vacas, 11 chegadas e
saídas do cocho e os dois estados (comendo e parado). Na janela, **espaço**
pausa e continua, **d** liga e desliga o painel do fluxo óptico e **q** encerra.
As saídas de um trecho recebem o sufixo `_trecho_INICIO-FIM`, sem sobrescrever
os resultados completos.

### 3. Seu próprio vídeo

1. Coloque o vídeo em `data/videos/` e ajuste `video:` no `config.yaml`.
2. Desenhe o cocho uma vez por câmera (clique nos vértices; Backspace desfaz;
   Enter confirma):
   ```bash
   python -m src.main --selecionar-roi
   ```
3. Rode o pipeline (espaço pausa, `d` liga o painel de debug, `q` encerra):
   ```bash
   python -m src.main
   ```

| Opção | Efeito |
|---|---|
| `--config` | Arquivo de configuração (`config.yaml` ou `configs/mmcows_cam3.yaml`) |
| `--video` | Vídeo, índice da webcam (`0`), pasta ou `.zip` de imagens |
| `--roi` | Arquivo JSON do polígono do cocho |
| `--detector mog2\|yolo` | Escolhe o detector |
| `--debug` | Painel lateral com a máscara do MOG2 (se houver) e o fluxo óptico em HSV |
| `--cache-deteccoes` | Salva ou reutiliza as detecções (`.npz`) |
| `--sem-janela` / `--sem-video` | Não abre janela / não grava o vídeo anotado |
| `--inicio N` | Começa no quadro N (no MmCows, N segundos após 12h00) |
| `--max-frames N` | Processa no máximo N quadros |

## Saídas (`outputs/`)

| Arquivo | Conteúdo |
|---|---|
| `*_anotado.mp4` | Vídeo com cocho, IDs, trajetórias e cronômetro (verde = comendo, laranja = parado). No MmCows o vídeo é acelerado 10× |
| `*_resumo.csv` / `.png` | Tempo visível, no cocho, comendo e parado e nº de visitas por trilha |
| `*_linha_do_tempo.csv` / `.png` | Intervalos de cada trilha no cocho (gráfico de Gantt) |
| `*_trilhas.csv` | Uma linha por trilha por quadro: caixa, fração no cocho, movimento e estado |
| `*_avaliacao_*` | Métricas contra o ground truth: matriz de confusão, ROC, tempo por vaca |

As figuras deste README ficam em `docs/img/` e são geradas a partir dessas
saídas com `python scripts/gerar_figuras_readme.py`.

## Dataset MmCows

> Vu, H. et al. *MmCows: A Multimodal Dataset for Dairy Cattle Monitoring.*
> NeurIPS 2024 (Datasets and Benchmarks). https://huggingface.co/datasets/neis-lab/mmcows
> — licença CC BY-NC-SA 4.0 (uso acadêmico, não comercial).

16 vacas holandesas num curral coberto, 4 câmeras fixas. Usamos:

- **imagens da câmera 3**, que mostra o cocho em toda a lateral esquerda: 25/07, 12h–15h, 1 imagem por segundo (10.800 imagens, 4480×2800, lidas a 1120×700);
- **ID e caixa de cada vaca a cada 15 s** (720 quadros anotados, 8.136 caixas);
- **comportamento de cada vaca a cada 1 s**: `0` desconhecido, `1` andando, `2` em pé, `3` comendo (cabeça alta), `4` comendo (cabeça baixa), `5` se lambendo, `6` bebendo, `7` deitada.

O estado real de cada vaca é *no cocho* quando sua caixa anotada cai no
polígono (`data/rois/mmcows_cam3.json`), e *comendo* quando, além disso, o
comportamento é 3 ou 4. As caixas previstas são associadas às reais pelo
Algoritmo Húngaro (IoU ≥ 0,3) em cada quadro anotado.

## Resultados (MmCows, câmera 3, 3 horas)

### Detecção e rastreamento

| Detector | Recall geral | Recall no cocho | Precisão¹ | Tempo/quadro (CPU) |
|---|---:|---:|---:|---:|
| MOG2 (mediana + morfologia) | 1,9% | 3,4% | 39,3% | ~0,1 s |
| YOLO11s, 1120 px | **63,3%** | **81,3%** | 60,2% | ~0,3 s |

¹ A precisão é subestimada: o YOLO também detecta vacas de outros currais ao
fundo, que não são anotadas.

**Por que o MOG2 falha aqui.** As vacas comem lado a lado, encostadas na
cerca. Na máscara de primeiro plano elas, a cerca e as manchas de sol formam um
único blob contínuo, impossível de separar por contornos. Além disso, as partes
pretas da pelagem holandesa se confundem com o piso escuro. Isso foi testado
com taxas de aprendizado de 0 a 0,001, limiares de variância 16 e 32 e com
diferença absoluta para o fundo mediano: o recall no cocho nunca passou de 20%.
A subtração de fundo funciona bem no vídeo sintético (animais separados), mas
não em cenas reais com oclusão.

### Tempo no cocho por vaca

Com o YOLO, o tempo estimado no cocho tem **correlação r = 0,94** com o tempo
real nas 14 vacas que visitaram o cocho. O sistema **subestima** o tempo (erro
absoluto médio de 451 s em ~2.300 s), por causa das vacas que o detector perde
quando estão muito encobertas.

<p align="center"><img src="docs/img/tempo_por_vaca.png" width="420" alt="Tempo no cocho real x previsto por vaca"></p>

A linha do tempo abaixo compara, para cada vaca, a anotação real (linha de
baixo) com a previsão do sistema (linha de cima), amostradas a cada 15 s. O
sistema acerta bem a chegada e a saída de cada vaca do cocho; os buracos na
previsão são quadros em que o detector perdeu a vaca, e o laranja espalhado
mostra a confusão entre comendo e parado.

![Linha do tempo real x previsto por vaca](docs/img/linha_do_tempo_vacas.png)

### Comendo × parado (fluxo óptico)

O limiar foi calibrado na 1ª metade (12h–13h30) e avaliado na 2ª (13h30–15h).

| | Valor |
|---|---:|
| Movimento médio comendo / parado | 0,48 / 1,14 px/quadro |
| AUC (calibração) | 0,71 |
| Acurácia balanceada no teste | **70,8%** (referência: 50%) |
| Recall comendo / parado no teste | 55% / 60% |

![Curva ROC e distribuição do movimento das vacas comendo e paradas no cocho](docs/img/roc_fluxo.png)

As duas distribuições se sobrepõem bastante perto de zero: muitas vacas
paradas no cocho também ficam imóveis, e é isso que limita a AUC a 0,70. A
separação vem da cauda direita, onde quase só há vacas paradas (olhando em
volta ou se reposicionando).

<p align="center"><img src="docs/img/confusao.png" width="380" alt="Matriz de confusão do estado no cocho no teste"></p>

Na matriz de confusão (2ª metade), os erros se concentram na linha *comendo*:
343 instantes previstos como *parado* (o fluxo óptico) e 285 como *fora* (vacas
que o detector não encontrou ou que a trilha ainda não tinha confirmado no
cocho).

**A hipótese inicial estava errada.** Esperávamos que a mastigação gerasse
mais movimento. A 1 imagem por segundo, porém, a mastigação não aparece entre
quadros consecutivos. O que se vê é o contrário: a vaca *comendo* fica de
cabeça baixa e estável, enquanto a vaca *parada* no cocho levanta a cabeça,
olha em volta e se reposiciona. Por isso a regra calibrada é "comendo se
movimento < limiar" (`sentido: menor` no config).

**Desbalanceamento.** Cerca de 95% do tempo no cocho é de fato comendo, então
o classificador trivial "sempre comendo" tem 95% de acurácia simples. Por isso
reportamos a acurácia balanceada.

**Overfitting com poucos dados.** Com o MOG2, só 45 amostras ficaram disponíveis
para calibrar o limiar. Ele chegou a 94% de acurácia balanceada na calibração e
caiu para 22% no teste, um exemplo da importância de separar calibração e teste.

## Limitações

- **Oclusão:** vacas lado a lado se fundem no MOG2. Mesmo o YOLO perde ~19% das
  vacas no cocho.
- **Trocas de ID:** a 1 quadro/s o deslocamento entre quadros é grande e
  qualquer detecção perdida fragmenta a trilha (1.082 trocas amostradas a cada
  15 s). Por isso o sistema mede *visitas* e não a identidade de longo prazo.
  A avaliação por vaca usa a associação com o ground truth em cada instante.
- **Taxa de amostragem:** a 1 quadro/s o fluxo óptico não capta a mastigação,
  só a postura e o deslocamento da cabeça.
- **Iluminação:** manchas de sol se movem ao longo do dia dentro do cocho e
  geram primeiro plano falso no MOG2.
- **Ground truth do cocho:** o polígono define o que é "no cocho" tanto no real
  quanto no previsto. Parte do cocho aparece só na câmera 4.
- **Generalização:** os limiares foram calibrados para uma câmera, um dia e um
  intervalo de 3 horas.

## Melhorias futuras

- Ajuste fino (fine-tuning) do YOLO com as 20 mil caixas anotadas do MmCows.
- Reidentificação pelo padrão de manchas (descritores SIFT/ORB) para manter a
  identidade de cada vaca entre visitas.
- Vídeo a 25–30 quadros/s para captar a mastigação no fluxo óptico.
- Fusão das câmeras 3 e 4 para cobrir o cocho inteiro.

## Estrutura

```
├── config.yaml                  # parâmetros (vídeo sintético / vídeo próprio)
├── configs/mmcows_cam3.yaml     # parâmetros do MmCows, câmera 3
├── requirements.txt
├── src/
│   ├── main.py                  # aplicação (orquestra o pipeline)
│   ├── fonte.py                 # vídeo, pasta ou zip de imagens; fundo por mediana
│   ├── detector.py              # MOG2 e YOLO
│   ├── tracker.py               # SORT (Kalman + Húngaro)
│   ├── flow.py                  # fluxo óptico de Farnebäck
│   ├── roi.py                   # polígono do cocho
│   ├── feeding.py               # cronômetro, histerese e relatórios
│   └── visualize.py             # desenho no vídeo e gráficos
├── evaluation/
│   ├── evaluate.py              # avaliação genérica (anotação manual)
│   └── avaliar_mmcows.py        # avaliação contra o ground truth do MmCows
├── scripts/
│   ├── gerar_video_sintetico.py
│   ├── baixar_mmcows.py
│   └── gerar_figuras_readme.py  # figuras de docs/img a partir de outputs/
├── data/
│   ├── rois/                    # polígonos do cocho
│   ├── ground_truth/            # anotações do vídeo sintético
│   ├── videos/ , mmcows/        # dados (não versionados)
├── docs/img/                    # figuras do README
└── outputs/                     # resultados (não versionados)
```

## Bibliotecas

OpenCV (MOG2, Kalman, Farnebäck, morfologia), NumPy, SciPy
(`linear_sum_assignment`), pandas, matplotlib, PyYAML e Ultralytics (YOLO11).

## Referências

- Vu, H. et al. *MmCows: A Multimodal Dataset for Dairy Cattle Monitoring*. NeurIPS, 2024.
- Zivkovic, Z. *Improved adaptive Gaussian mixture model for background subtraction*. ICPR, 2004.
- Bewley, A. et al. *Simple Online and Realtime Tracking*. ICIP, 2016.
- Farnebäck, G. *Two-frame motion estimation based on polynomial expansion*. SCIA, 2003.
- Kalman, R. E. *A new approach to linear filtering and prediction problems*. 1960.
- Kuhn, H. W. *The Hungarian method for the assignment problem*. 1955.

## Equipe

- João Victor Borges Tavares
- Renan Godoi
