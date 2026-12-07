"""Gera um vídeo sintético simples para testar o pipeline sem dados reais.

Fundo com textura de terra + um cocho; "bovinos" são elipses marrons que
caminham até o cocho, ficam lá (alguns balançando a cabeça = comendo,
outros parados) e depois vão embora. Também grava o ground truth e o ROI.

    python scripts/gerar_video_sintetico.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

W, H, FPS = 960, 540, 25
COCHO = [(80, 380), (880, 380), (880, 460), (80, 460)]

# (x do cocho, frame chegada, frame saída, come?)
# Os primeiros frames ficam vazios para o MOG2 aprender o fundo.
ANIMAIS = [
    (180, 100, 410, True),
    (420, 140, 340, False),
    (660, 120, 480, True),
    (420, 470, 540, True),
]


def fundo(rng):
    base = np.full((H, W, 3), (70, 110, 140), np.uint8)
    ruido = rng.integers(-12, 12, (H, W, 1))
    base = np.clip(base.astype(int) + ruido, 0, 255).astype(np.uint8)
    cv2.fillPoly(base, [np.array(COCHO)], (60, 60, 60))
    cv2.rectangle(base, (80, 395), (880, 445), (40, 120, 160), -1)  # ração
    return base


def posicao(x_cocho, chegada, saida, f):
    """Animal entra por cima, desce até o cocho, fica, e sobe de volta."""
    alvo_y, inicio_y, caminhada = 330, -60, 60
    if f < chegada - caminhada or f > saida + caminhada:
        return None
    if f < chegada:
        y = inicio_y + (alvo_y - inicio_y) * (f - (chegada - caminhada)) / caminhada
    elif f <= saida:
        y = alvo_y
    else:
        y = alvo_y - (alvo_y - inicio_y) * (f - saida) / caminhada
    return x_cocho, int(y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--saida", default="data/videos/sintetico.mp4")
    p.add_argument("--frames", type=int, default=620)
    a = p.parse_args()
    rng = np.random.default_rng(0)
    bg = fundo(rng)
    Path(a.saida).parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(a.saida, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

    for f in range(a.frames):
        img = bg.copy()
        for i, (x, ch, sa, come) in enumerate(ANIMAIS):
            pos = posicao(x, ch, sa, f)
            if pos is None:
                continue
            cx, cy = pos
            cor = (30 + 15 * i, 50 + 10 * i, 90 + 10 * i)
            cv2.ellipse(img, (cx, cy), (55, 85), 0, 0, 360, cor, -1)          # corpo
            balanco = int(10 * np.sin(f * 0.9)) if (come and ch <= f <= sa) else 0
            cv2.ellipse(img, (cx + balanco, cy + 95 + abs(balanco) // 2), (28, 34),
                        0, 0, 360, cor, -1)                                   # cabeça
        img = np.clip(img.astype(int) + rng.integers(-4, 4, img.shape), 0, 255).astype(np.uint8)
        out.write(img)
    out.release()

    Path("data/roi_sintetico.json").write_text(json.dumps({"pontos": COCHO}, indent=2))
    linhas = ["animal,estado,inicio_s,fim_s"]
    for i, (_, ch, sa, come) in enumerate(ANIMAIS, 1):
        linhas.append(f"A{i},{'comendo' if come else 'parado'},{ch / FPS:.2f},{sa / FPS:.2f}")
    Path("data/ground_truth/sintetico_gt.csv").write_text("\n".join(linhas) + "\n")
    print(f"Vídeo: {a.saida}\nROI: data/roi_sintetico.json\nGT: data/ground_truth/sintetico_gt.csv")


if __name__ == "__main__":
    main()
