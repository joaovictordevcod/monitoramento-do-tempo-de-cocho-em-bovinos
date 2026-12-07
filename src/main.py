"""Aplicação principal: monitoramento do tempo de cocho em bovinos.

Uso:
    python -m src.main --selecionar-roi          # 1ª vez: desenha o cocho
    python -m src.main                           # processa a fonte do config.yaml
    python -m src.main --config configs/mmcows_cam3.yaml --debug

Demonstração (trecho de 10 min com detecções em cache, roda em ~1–2 min):
    python -m src.main --config configs/mmcows_cam3.yaml \
        --cache-deteccoes outputs/mmcows_cam3_yolo_deteccoes.npz \
        --inicio 5700 --max-frames 600 --sem-video

Teclas na janela: espaço pausa/continua, d liga/desliga máscara e fluxo, q sai.

A fonte pode ser um vídeo, a webcam (0), uma pasta ou um .zip de imagens.

Etapas por quadro:
    1. Detecção (MOG2 ou YOLO)       -> caixas dos bovinos
    2. Rastreamento (SORT)           -> IDs persistentes
    3. Fluxo óptico (Farnebäck)      -> magnitude de movimento
    4. Lógica do cocho               -> cronômetro e estado de cada ID
    5. Visualização                  -> vídeo anotado
Ao final: CSVs, gráficos e alertas em outputs/.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from .detector import criar_detector
from .feeding import MonitorCocho
from .flow import AnalisadorMovimento
from .fonte import FonteQuadros, fundo_por_mediana
from .roi import FeederROI, selecionar_roi_interativo
from .tracker import SortTracker
from .visualize import (desenhar_painel, desenhar_roi, desenhar_trilhas,
                        grafico_linha_do_tempo, grafico_resumo, mosaico_debug)


def parse_args():
    p = argparse.ArgumentParser(description="Monitoramento do tempo de cocho em bovinos")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--video", help="sobrescreve a fonte (vídeo, webcam, pasta ou .zip)")
    p.add_argument("--roi", help="sobrescreve o arquivo do polígono do cocho")
    p.add_argument("--detector", choices=["mog2", "yolo"], help="sobrescreve o detector")
    p.add_argument("--selecionar-roi", action="store_true", help="desenha o cocho e salva")
    p.add_argument("--debug", action="store_true", help="mostra máscara do MOG2 e fluxo óptico")
    p.add_argument("--sem-janela", action="store_true", help="não abre janela (só grava arquivos)")
    p.add_argument("--sem-video", action="store_true", help="não grava o vídeo anotado")
    p.add_argument("--max-frames", type=int, default=0, help="processa no máximo N quadros")
    p.add_argument("--inicio", type=int, default=0,
                   help="começa no quadro N (no MmCows, N segundos após 12h00)")
    p.add_argument("--cache-deteccoes", help="arquivo .npz: reutiliza as detecções se existir, "
                   "senão salva ao final (evita rodar o YOLO de novo ao ajustar limiares)")
    return p.parse_args()


def redimensionar(frame, largura):
    if not largura or frame.shape[1] == largura:
        return frame
    escala = largura / frame.shape[1]
    return cv2.resize(frame, (largura, int(frame.shape[0] * escala)), interpolation=cv2.INTER_AREA)


def main():
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    origem = args.video or cfg["video"]
    roi_path = Path(args.roi or cfg["roi"])
    if args.detector:
        cfg["detector"]["tipo"] = args.detector
    saida = Path(cfg["output_dir"])
    saida.mkdir(parents=True, exist_ok=True)

    fonte = FonteQuadros(origem, fps=cfg.get("fps"), reducao=cfg.get("reducao_leitura", 1))
    fps = fonte.fps
    def preparar(q):
        return redimensionar(q, cfg.get("resize_width"))

    if args.inicio:
        if len(fonte) and args.inicio >= len(fonte):
            raise SystemExit(f"--inicio {args.inicio} além do fim da fonte ({len(fonte)} quadros).")
        fonte.posicionar(args.inicio)
    frame = fonte.proximo()
    if frame is None:
        raise SystemExit("Fonte vazia.")
    frame = preparar(frame)

    # ---------------------------------------------------------------- ROI
    if args.selecionar_roi or not roi_path.exists():
        print("Desenhe o polígono do cocho na janela.")
        roi = selecionar_roi_interativo(frame)
        roi.salvar(roi_path)
        print(f"Cocho salvo em {roi_path}")
        if args.selecionar_roi:
            return
    roi = FeederROI.carregar(roi_path)

    # ------------------------------------------------------- componentes
    cache_path = Path(args.cache_deteccoes) if args.cache_deteccoes else None
    cache: dict[str, np.ndarray] | None = None
    if cache_path and cache_path.exists():
        cache = dict(np.load(cache_path))
        print(f"Usando detecções em cache: {cache_path} ({len(cache)} quadros)")
    novas_deteccoes: dict[str, np.ndarray] = {}

    detector = criar_detector(cfg["detector"])
    n_mediana = cfg["detector"].get("mog2", {}).get("fundo_mediana", 0)
    if cfg["detector"]["tipo"] == "mog2" and n_mediana and len(fonte) > 0 and cache is None:
        print(f"Estimando o fundo pela mediana de {n_mediana} quadros...")
        fundo = fundo_por_mediana(fonte, n_mediana, preparar)
        cv2.imwrite(str(saida / "fundo_mediana.jpg"), fundo)
        detector.inicializar_fundo(fundo)
        fonte.posicionar(args.inicio)
        frame = preparar(fonte.proximo())

    tracker = SortTracker(**cfg["tracker"])
    analisador = AnalisadorMovimento()
    c = cfg["cocho"]
    monitor = MonitorCocho(fps, overlap_threshold=c["overlap_threshold"],
                           frames_entrada=c["frames_entrada"], frames_saida=c["frames_saida"],
                           min_frames_animal=c["min_frames_animal"], **cfg["fluxo"])

    nome = f"{cfg.get('nome', Path(str(origem)).stem)}_{cfg['detector']['tipo']}"
    restantes = len(fonte) - args.inicio
    total = restantes if args.max_frames == 0 else min(restantes, args.max_frames)
    if args.inicio or args.max_frames:
        # trecho parcial: nome próprio para não sobrescrever os resultados completos
        nome += f"_trecho_{args.inicio}-{args.inicio + total}"
    escritor = None
    frame_idx, t0 = args.inicio, time.time()
    debug, pausado = args.debug, False

    while frame is not None:
        # 1. detecção  2. rastreamento  3. fluxo óptico  4. lógica do cocho
        chave = str(frame_idx)
        if cache is not None and chave in cache:
            deteccoes = cache[chave]
        else:
            deteccoes = detector.detectar(frame)
            novas_deteccoes[chave] = deteccoes
        trilhas = tracker.atualizar(deteccoes)
        analisador.atualizar(frame)
        animais = monitor.atualizar(frame_idx, trilhas, roi, analisador, frame.shape,
                                    timestamp_unix=fonte.timestamp_unix(frame_idx))

        # 5. visualização
        if not (args.sem_video and args.sem_janela):
            vis = frame.copy()
            desenhar_roi(vis, roi)
            desenhar_trilhas(vis, trilhas, animais, monitor)
            desenhar_painel(vis, frame_idx, fps, animais, trilhas)
            if debug:
                vis = mosaico_debug(vis, detector.ultima_mascara, analisador.visualizacao())

            if not args.sem_video:
                if escritor is None:
                    h, w = vis.shape[:2]
                    # para imagens a 1 fps, acelera o vídeo de saída
                    fps_saida = cfg.get("fps_saida", fps)
                    escritor = cv2.VideoWriter(str(saida / f"{nome}_anotado.mp4"),
                                               cv2.VideoWriter_fourcc(*"mp4v"), fps_saida, (w, h))
                escritor.write(vis)

            if not args.sem_janela:
                cv2.imshow("Monitoramento do cocho (espaco pausa, d debug, q sai)", vis)
                tecla = cv2.waitKey(0 if pausado else 1) & 0xFF
                if tecla == ord("q"):
                    break
                if tecla == ord(" "):
                    pausado = not pausado
                elif tecla == ord("d"):
                    debug = not debug

        frame_idx += 1
        feitos = frame_idx - args.inicio
        if feitos % 500 == 0:
            vel = feitos / (time.time() - t0)
            print(f"  {feitos}/{total} quadros ({vel:.1f} quadros/s)", flush=True)
        if args.max_frames and feitos >= args.max_frames:
            break
        frame = fonte.proximo()
        if frame is not None:
            frame = preparar(frame)

    fonte.fechar()
    if escritor:
        escritor.release()
    cv2.destroyAllWindows()
    feitos = frame_idx - args.inicio
    velocidade = feitos / max(time.time() - t0, 1e-9)
    if cache_path and novas_deteccoes:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **{**(cache or {}), **novas_deteccoes})
        print(f"Detecções salvas em cache: {cache_path}")

    # ---------------------------------------------------------- relatórios
    resumo = monitor.resumo()
    timeline = monitor.linha_do_tempo()
    resumo.to_csv(saida / f"{nome}_resumo.csv", index=False)
    timeline.to_csv(saida / f"{nome}_linha_do_tempo.csv", index=False)
    monitor.trilhas_por_quadro().to_csv(saida / f"{nome}_trilhas.csv", index=False)
    if not resumo.empty:
        grafico_resumo(resumo, saida / f"{nome}_resumo.png")
    if not timeline.empty:
        grafico_linha_do_tempo(timeline, saida / f"{nome}_linha_do_tempo.png")

    print(f"\nQuadros processados: {feitos}  |  {velocidade:.1f} quadros/s")
    print("\nResumo por animal:")
    print(resumo.to_string(index=False) if not resumo.empty else "  (nenhum animal confirmado)")
    alertas = monitor.alertas(resumo, cfg["alertas"]["fracao_media"])
    if not alertas.empty:
        print("\nALERTA — animais comendo abaixo do esperado:")
        print(alertas[["id", "tempo_comendo_s"]].to_string(index=False))
    print(f"\nResultados salvos em {saida}/")


if __name__ == "__main__":
    main()
