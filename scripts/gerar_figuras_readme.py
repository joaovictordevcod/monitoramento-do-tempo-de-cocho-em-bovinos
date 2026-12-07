"""Gera as figuras do README em docs/img/ a partir dos resultados em outputs/.

Rode depois de src.main e evaluation.avaliar_mmcows:

    python scripts/gerar_figuras_readme.py [--prefixo outputs/mmcows_cam3_yolo]
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

DESTINO = Path("docs/img")
CORES = {"comendo": "#2ca02c", "parado": "#ff7f0e"}


def linha_do_tempo_por_vaca(detalhado: Path, saida: Path) -> None:
    """Gantt real x previsto por vaca (amostras a cada 15 s)."""
    df = pd.read_csv(detalhado)
    t0 = df["t_unix"].min()
    df["min"] = (df["t_unix"] - t0) / 60
    passo = df["t_unix"].sort_values().diff().replace(0, pd.NA).dropna().median() / 60
    vacas = sorted(v for v, g in df.groupby("vaca") if (g["estado_real"] != "fora").any())

    fig, ax = plt.subplots(figsize=(11, 0.55 * len(vacas) + 1.5))
    rotulos, ys = [], []
    for i, vaca in enumerate(vacas):
        g = df[df["vaca"] == vaca]
        base = i * 3
        for dy, col in ((1, "estado_real"), (0, "estado_prev")):
            for estado, cor in CORES.items():
                m = g[g[col] == estado]["min"]
                ax.broken_barh([(x, passo) for x in m], (base + dy + 0.1, 0.8),
                               facecolors=cor, edgecolors="none")
        rotulos += [f"C{vaca:02d} prev", f"C{vaca:02d} real"]
        ys += [base + 0.5, base + 1.5]
    ax.set_yticks(ys, rotulos, fontsize=7)
    ax.set_xlabel("minutos desde 12h00")
    ax.set_xlim(0, df["min"].max() + passo)
    ax.set_ylim(-0.5, len(vacas) * 3 - 0.5)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    ax.set_title("Tempo no cocho por vaca: anotação real x previsto pelo sistema")
    ax.legend(handles=[Patch(color=c, label=e) for e, c in CORES.items()],
              loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(saida, dpi=110)
    plt.close(fig)


def quadro_anotado(trilhas: Path, video: Path, saida: Path) -> int:
    """Extrai do vídeo anotado um quadro ilustrativo: várias vacas comendo e
    uma ou duas paradas (mostra os dois estados sem poluir a imagem)."""
    df = pd.read_csv(trilhas)
    cont = df.groupby("frame")["estado"].agg(
        comendo=lambda s: (s == "comendo").sum(),
        parado=lambda s: (s == "parado").sum(),
        total="size")
    cont = cont[cont["parado"].between(1, 2)]
    # mais vacas comendo; em empate, menos caixas na cena
    frame = int(cont.sort_values(["comendo", "total"], ascending=[False, True]).index[0])

    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"não consegui ler o quadro {frame} de {video}")
    cv2.imwrite(str(saida), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return frame


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prefixo", default="outputs/mmcows_cam3_yolo")
    a = p.parse_args()
    DESTINO.mkdir(parents=True, exist_ok=True)
    pre = a.prefixo

    for origem, nome in [(f"{pre}_avaliacao_tempo_por_vaca.png", "tempo_por_vaca.png"),
                         (f"{pre}_avaliacao_roc.png", "roc_fluxo.png"),
                         (f"{pre}_avaliacao_confusao.png", "confusao.png")]:
        shutil.copy(origem, DESTINO / nome)

    linha_do_tempo_por_vaca(Path(f"{pre}_avaliacao_detalhado.csv"),
                            DESTINO / "linha_do_tempo_vacas.png")
    frame = quadro_anotado(Path(f"{pre}_trilhas.csv"), Path(f"{pre}_anotado.mp4"),
                           DESTINO / "quadro_anotado.jpg")
    print(f"quadro anotado: frame {frame}")
    print(f"figuras em {DESTINO}/")


if __name__ == "__main__":
    main()
