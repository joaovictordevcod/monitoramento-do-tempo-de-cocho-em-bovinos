"""Aplicação principal: monitoramento do tempo de cocho em bovinos.

Uso:
    python -m src.main --selecionar-roi          # 1ª vez: desenha o cocho
    python -m src.main                           # processa o vídeo do config.yaml
    python -m src.main --video outro.mp4 --detector yolo --debug

Etapas por frame:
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
import yaml

from .detector import criar_detector
from .feeding import MonitorCocho
from .flow import AnalisadorMovimento
from .roi import FeederROI, selecionar_roi_interativo
from .tracker import SortTracker
from .visualize import (desenhar_painel, desenhar_roi, desenhar_trilhas,
                        grafico_linha_do_tempo, grafico_resumo, mosaico_debug)


def parse_args():
    p = argparse.ArgumentParser(description="Monitoramento do tempo de cocho em bovinos")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--video", help="sobrescreve o vídeo do config (caminho ou índice da webcam)")
    p.add_argument("--roi", help="sobrescreve o arquivo do polígono do cocho")
    p.add_argument("--detector", choices=["mog2", "yolo"], help="sobrescreve o detector")
    p.add_argument("--selecionar-roi", action="store_true", help="desenha o cocho e salva")
    p.add_argument("--debug", action="store_true", help="mostra máscara do MOG2 e fluxo óptico")
    p.add_argument("--sem-janela", action="store_true", help="não abre janela (só grava arquivos)")
    p.add_argument("--max-frames", type=int, default=0, help="processa no máximo N frames")
    return p.parse_args()


def redimensionar(frame, largura):
    if not largura or frame.shape[1] == largura:
        return frame
    escala = largura / frame.shape[1]
    return cv2.resize(frame, (largura, int(frame.shape[0] * escala)))


def main():
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    video = args.video or cfg["video"]
    roi_path = Path(args.roi or cfg["roi"])
    if args.detector:
        cfg["detector"]["tipo"] = args.detector
    saida = Path(cfg["output_dir"])
    saida.mkdir(parents=True, exist_ok=True)

    fonte = int(video) if str(video).isdigit() else video
    cap = cv2.VideoCapture(fonte)
    if not cap.isOpened():
        raise SystemExit(f"Não foi possível abrir o vídeo: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Vídeo vazio.")
    frame = redimensionar(frame, cfg["resize_width"])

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
    detector = criar_detector(cfg["detector"])
    tracker = SortTracker(**cfg["tracker"])
    analisador = AnalisadorMovimento()
    c = cfg["cocho"]
    monitor = MonitorCocho(fps, overlap_threshold=c["overlap_threshold"],
                           frames_entrada=c["frames_entrada"], frames_saida=c["frames_saida"],
                           min_frames_animal=c["min_frames_animal"], **cfg["fluxo"])

    nome = f"{Path(str(video)).stem}_{cfg['detector']['tipo']}"
    escritor = None
    frame_idx, t0 = 0, time.time()

    while ok:
        # 1. detecção  2. rastreamento  3. fluxo óptico  4. lógica do cocho
        deteccoes = detector.detectar(frame)
        trilhas = tracker.atualizar(deteccoes)
        analisador.atualizar(frame)
        animais = monitor.atualizar(frame_idx, trilhas, roi, analisador, frame.shape)

        # 5. visualização
        vis = frame.copy()
        desenhar_roi(vis, roi)
        desenhar_trilhas(vis, trilhas, animais, monitor)
        desenhar_painel(vis, frame_idx, fps, animais)
        if args.debug:
            vis = mosaico_debug(vis, detector.ultima_mascara, analisador.visualizacao())

        if escritor is None:
            h, w = vis.shape[:2]
            escritor = cv2.VideoWriter(str(saida / f"{nome}_anotado.mp4"),
                                       cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        escritor.write(vis)

        if not args.sem_janela:
            cv2.imshow("Monitoramento do cocho (q para sair)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_idx += 1
        if args.max_frames and frame_idx >= args.max_frames:
            break
        ok, frame = cap.read()
        if ok:
            frame = redimensionar(frame, cfg["resize_width"])

    cap.release()
    if escritor:
        escritor.release()
    cv2.destroyAllWindows()
    velocidade = frame_idx / max(time.time() - t0, 1e-9)

    # ---------------------------------------------------------- relatórios
    resumo = monitor.resumo()
    timeline = monitor.linha_do_tempo()
    resumo.to_csv(saida / f"{nome}_resumo.csv", index=False)
    timeline.to_csv(saida / f"{nome}_linha_do_tempo.csv", index=False)
    if not resumo.empty:
        grafico_resumo(resumo, saida / f"{nome}_resumo.png")
    if not timeline.empty:
        grafico_linha_do_tempo(timeline, saida / f"{nome}_linha_do_tempo.png")

    print(f"\nFrames processados: {frame_idx}  |  {velocidade:.1f} FPS")
    print("\nResumo por animal:")
    print(resumo.to_string(index=False) if not resumo.empty else "  (nenhum animal confirmado)")
    alertas = monitor.alertas(resumo, cfg["alertas"]["fracao_media"])
    if not alertas.empty:
        print("\n⚠ ALERTA — animais comendo abaixo do esperado:")
        print(alertas[["id", "tempo_comendo_s"]].to_string(index=False))
    print(f"\nResultados salvos em {saida}/")


if __name__ == "__main__":
    main()
