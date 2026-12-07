"""Fluxo óptico denso (Gunnar Farnebäck, 2003).

Para cada pixel estimamos o vetor de deslocamento (dx, dy) entre dois frames
consecutivos. Dentro do cocho, um bovino comendo move a cabeça/mandíbula
continuamente (magnitude alta), enquanto um bovino apenas parado gera pouco
movimento. A magnitude média na região do animal é o critério de decisão.
"""
from __future__ import annotations

import cv2
import numpy as np


class AnalisadorMovimento:
    def __init__(self):
        self.anterior: np.ndarray | None = None
        self.magnitude: np.ndarray | None = None
        self.fluxo: np.ndarray | None = None

    def atualizar(self, frame: np.ndarray) -> None:
        cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.anterior is None:
            self.anterior = cinza
            self.magnitude = np.zeros_like(cinza, dtype=np.float32)
            return
        self.fluxo = cv2.calcOpticalFlowFarneback(
            self.anterior, cinza, None,
            pyr_scale=0.5, levels=3, winsize=15,   # pirâmide p/ movimentos maiores
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
        mag, _ = cv2.cartToPolar(self.fluxo[..., 0], self.fluxo[..., 1])
        # Compensa vibração global da câmera subtraindo a mediana da cena.
        self.magnitude = np.clip(mag - np.median(mag), 0, None)
        self.anterior = cinza

    def movimento_na_regiao(self, bbox: np.ndarray, mascara: np.ndarray | None = None) -> float:
        """Magnitude média do fluxo na caixa (opcionalmente só onde mascara=1)."""
        if self.magnitude is None:
            return 0.0
        h, w = self.magnitude.shape
        x1, y1, x2, y2 = np.clip(np.round(bbox[:4]).astype(int), 0, [w, h, w, h])
        regiao = self.magnitude[y1:y2, x1:x2]
        if mascara is not None:
            m = mascara[y1:y2, x1:x2].astype(bool)
            regiao = regiao[m]
        return float(regiao.mean()) if regiao.size else 0.0

    def visualizacao(self) -> np.ndarray | None:
        """Imagem HSV clássica: matiz = direção, brilho = magnitude."""
        if self.fluxo is None:
            return None
        mag, ang = cv2.cartToPolar(self.fluxo[..., 0], self.fluxo[..., 1])
        hsv = np.zeros((*mag.shape, 3), dtype=np.uint8)
        hsv[..., 0] = ang * 180 / np.pi / 2
        hsv[..., 1] = 255
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
