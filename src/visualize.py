"""Desenho dos resultados no vídeo e gráficos finais."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # gera arquivos sem precisar de interface gráfica
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .feeding import COMENDO, FORA, PARADO

CORES = {FORA: (180, 180, 180), PARADO: (0, 165, 255), COMENDO: (0, 200, 0)}  # BGR


def desenhar_roi(frame, roi) -> None:
    sobreposicao = frame.copy()
    cv2.fillPoly(sobreposicao, [roi.pontos], (0, 255, 255))
    cv2.addWeighted(sobreposicao, 0.2, frame, 0.8, 0, frame)
    cv2.polylines(frame, [roi.pontos], True, (0, 255, 255), 2)


def desenhar_trilhas(frame, trilhas, animais, monitor) -> None:
    for t in trilhas:
        a = animais.get(t.id)
        estado = a.estado if a else FORA
        cor = CORES[estado]
        x1, y1, x2, y2 = np.round(t.bbox).astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), cor, 2)
        pts = np.array(t.trajetoria, dtype=np.int32)
        if len(pts) > 1:
            cv2.polylines(frame, [pts], False, cor, 1)
        texto = f"ID {t.id}"
        if a and a.frames_cocho:
            texto += f" | {monitor.tempo(a.frames_cocho):.1f}s ({estado})"
        (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), cor, -1)
        cv2.putText(frame, texto, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)


def desenhar_painel(frame, frame_idx, fps, animais, trilhas) -> None:
    # conta só as trilhas visíveis neste quadro (animais guarda também as mortas)
    estados = [animais[t.id].estado for t in trilhas if t.id in animais]
    no_cocho = sum(e != FORA for e in estados)
    comendo = sum(e == COMENDO for e in estados)
    linhas = [f"Tempo: {frame_idx / fps:6.1f}s",
              f"No cocho: {no_cocho}   Comendo: {comendo}"]
    cv2.rectangle(frame, (0, 0), (290, 22 * len(linhas) + 8), (0, 0, 0), -1)
    for i, l in enumerate(linhas):
        cv2.putText(frame, l, (8, 22 * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


def mosaico_debug(frame, mascara, fluxo_vis) -> np.ndarray:
    """Frame anotado + máscara do MOG2 + fluxo óptico lado a lado (para o vídeo)."""
    h, w = frame.shape[:2]

    def painel(img, titulo, altura):
        img = cv2.resize(img, (w // 2, altura))
        cv2.rectangle(img, (0, 0), (w // 2, 24), (0, 0, 0), -1)
        cv2.putText(img, titulo, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return img

    f = fluxo_vis if fluxo_vis is not None else np.zeros_like(frame)
    titulo_fluxo = "Fluxo optico Farneback (cor = direcao, brilho = velocidade)"
    if mascara is None:  # YOLO: não há máscara de primeiro plano, o fluxo ocupa a lateral
        lateral = painel(f, titulo_fluxo, h)
    else:
        m = cv2.cvtColor(mascara, cv2.COLOR_GRAY2BGR)
        lateral = np.vstack([painel(m, "Mascara MOG2 (branco = primeiro plano)", h // 2),
                             painel(f, titulo_fluxo, h - h // 2)])
    return np.hstack([frame, lateral])


def grafico_linha_do_tempo(timeline: pd.DataFrame, caminho: Path) -> None:
    """Gráfico de Gantt: quando cada animal esteve comendo/parado no cocho."""
    fig, ax = plt.subplots(figsize=(11, 0.45 * max(len(timeline["id"].unique()), 4) + 1.5))
    ids = sorted(timeline["id"].unique())
    cores = {COMENDO: "#2ca02c", PARADO: "#ff7f0e"}
    for i, animal in enumerate(ids):
        for estado, grupo in timeline[timeline["id"] == animal].groupby("estado"):
            barras = list(zip(grupo["inicio_s"], grupo["fim_s"] - grupo["inicio_s"]))
            ax.broken_barh(barras, (i - 0.35, 0.7), color=cores[estado])
    ax.set_yticks(range(len(ids)), [f"ID {i}" for i in ids])
    ax.set_xlabel("tempo (s)")
    ax.set_title("Linha do tempo no cocho")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in cores.values()],
              labels=list(cores.keys()), loc="upper center",
              bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def grafico_resumo(resumo: pd.DataFrame, caminho: Path) -> None:
    """Barras empilhadas de tempo comendo x parado por animal."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = [f"ID {i}" for i in resumo["id"]]
    ax.bar(x, resumo["tempo_comendo_s"], color="#2ca02c", label="comendo")
    ax.bar(x, resumo["tempo_parado_cocho_s"], bottom=resumo["tempo_comendo_s"],
           color="#ff7f0e", label="parado no cocho")
    media = resumo.loc[resumo["tempo_no_cocho_s"] > 0, "tempo_comendo_s"].mean()
    if not np.isnan(media):
        ax.axhline(media, ls="--", color="k", lw=1, label=f"média comendo ({media:.1f}s)")
    ax.set_ylabel("tempo (s)")
    ax.set_title("Tempo no cocho por animal")
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
