"""Região de interesse (ROI) do cocho.

O cocho é descrito por um polígono desenhado pelo usuário uma única vez
(a câmera é fixa). A partir dele geramos uma máscara binária e medimos
quanto da caixa de cada bovino cai dentro do cocho.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


class FeederROI:
    def __init__(self, pontos: list[tuple[int, int]]):
        if len(pontos) < 3:
            raise ValueError("O polígono do cocho precisa de pelo menos 3 pontos.")
        self.pontos = np.array(pontos, dtype=np.int32)
        self._mask: np.ndarray | None = None

    # ------------------------------------------------------------------ I/O
    @classmethod
    def carregar(cls, caminho: str | Path) -> "FeederROI":
        dados = json.loads(Path(caminho).read_text())
        return cls([tuple(p) for p in dados["pontos"]])

    def salvar(self, caminho: str | Path) -> None:
        Path(caminho).parent.mkdir(parents=True, exist_ok=True)
        Path(caminho).write_text(json.dumps({"pontos": self.pontos.tolist()}, indent=2))

    # -------------------------------------------------------------- geometria
    def mascara(self, shape: tuple[int, ...]) -> np.ndarray:
        """Máscara binária (uint8, 0/1) do cocho, em cache para o tamanho do frame."""
        h, w = shape[:2]
        if self._mask is None or self._mask.shape != (h, w):
            self._mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(self._mask, [self.pontos], 1)
        return self._mask

    def fracao_dentro(self, bbox: np.ndarray, shape: tuple[int, ...]) -> float:
        """Fração da área da caixa [x1, y1, x2, y2] que está dentro do cocho."""
        mask = self.mascara(shape)
        h, w = mask.shape
        x1, y1, x2, y2 = np.clip(np.round(bbox[:4]).astype(int), 0, [w, h, w, h])
        area = (x2 - x1) * (y2 - y1)
        if area <= 0:
            return 0.0
        return float(mask[y1:y2, x1:x2].sum()) / area


def selecionar_roi_interativo(frame: np.ndarray) -> FeederROI:
    """Abre uma janela para o usuário clicar nos vértices do cocho.

    Clique esquerdo: adiciona ponto | Backspace/clique direito: desfaz
    Enter: confirma | Esc: cancela
    """
    pontos: list[tuple[int, int]] = []
    janela = "Selecione o cocho (Enter confirma, Backspace desfaz, Esc cancela)"

    def on_mouse(evento, x, y, *_):
        if evento == cv2.EVENT_LBUTTONDOWN:
            pontos.append((x, y))
        elif evento == cv2.EVENT_RBUTTONDOWN and pontos:
            pontos.pop()

    cv2.namedWindow(janela)
    cv2.setMouseCallback(janela, on_mouse)
    while True:
        vis = frame.copy()
        if pontos:
            cv2.polylines(vis, [np.array(pontos)], len(pontos) > 2, (0, 255, 255), 2)
            for p in pontos:
                cv2.circle(vis, p, 4, (0, 0, 255), -1)
        cv2.imshow(janela, vis)
        tecla = cv2.waitKey(20) & 0xFF
        if tecla in (13, 10) and len(pontos) >= 3:  # Enter
            break
        if tecla == 8 and pontos:  # Backspace
            pontos.pop()
        if tecla == 27:  # Esc
            cv2.destroyWindow(janela)
            raise SystemExit("Seleção do cocho cancelada.")
    cv2.destroyWindow(janela)
    return FeederROI(pontos)
