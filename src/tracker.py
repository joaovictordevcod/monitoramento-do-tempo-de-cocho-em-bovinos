"""Rastreamento multiobjeto no estilo SORT (Bewley et al., 2016).

* Filtro de Kalman com modelo de velocidade constante prevê onde cada bovino
  estará no próximo frame — isso mantém a trilha durante oclusões curtas.
* A associação detecção ↔ trilha é feita pelo Algoritmo Húngaro sobre uma
  matriz de custo 1 − IoU (Intersection over Union).
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matriz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU entre todas as caixas de `a` (N,4+) e `b` (M,4+)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def _bbox_para_z(b):   # [x1,y1,x2,y2] -> [cx, cy, w, h]
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w, h], dtype=np.float32)


def _x_para_bbox(x):   # estado [cx, cy, w, h, ...] -> [x1,y1,x2,y2]
    cx, cy, w, h = x[:4]
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class Trilha:
    _proximo_id = 1

    def __init__(self, bbox: np.ndarray):
        # Estado: [cx, cy, w, h, vcx, vcy, vw, vh]; medição: [cx, cy, w, h]
        kf = cv2.KalmanFilter(8, 4)
        kf.transitionMatrix = np.eye(8, dtype=np.float32)
        for i in range(4):
            kf.transitionMatrix[i, i + 4] = 1.0            # posição += velocidade
        kf.measurementMatrix = np.eye(4, 8, dtype=np.float32)
        kf.processNoiseCov = np.diag([1, 1, 1, 1, .05, .05, .01, .01]).astype(np.float32)
        kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 10
        kf.errorCovPost = np.diag([10, 10, 10, 10, 1000, 1000, 1000, 1000]).astype(np.float32)
        kf.statePost = np.zeros((8, 1), dtype=np.float32)
        kf.statePost[:4, 0] = _bbox_para_z(bbox)
        self.kf = kf

        self.id = Trilha._proximo_id
        Trilha._proximo_id += 1
        self.bbox = np.asarray(bbox[:4], dtype=float)
        self.hits = 1                 # nº total de associações
        self.hit_streak = 1           # associações consecutivas
        self.tempo_sem_update = 0
        self.trajetoria: deque = deque(maxlen=60)
        self.trajetoria.append(self.centro)

    @property
    def centro(self) -> tuple[int, int]:
        return int((self.bbox[0] + self.bbox[2]) / 2), int((self.bbox[1] + self.bbox[3]) / 2)

    def prever(self) -> np.ndarray:
        if self.kf.statePost[2, 0] + self.kf.statePost[6, 0] <= 0:
            self.kf.statePost[6, 0] = 0   # evita largura negativa
        if self.kf.statePost[3, 0] + self.kf.statePost[7, 0] <= 0:
            self.kf.statePost[7, 0] = 0
        x = self.kf.predict()
        if self.tempo_sem_update > 0:
            self.hit_streak = 0
        self.tempo_sem_update += 1
        self.bbox = _x_para_bbox(x.ravel())
        return self.bbox

    def atualizar(self, bbox: np.ndarray) -> None:
        x = self.kf.correct(_bbox_para_z(bbox).reshape(4, 1))
        self.bbox = _x_para_bbox(x.ravel())
        self.hits += 1
        self.hit_streak += 1
        self.tempo_sem_update = 0
        self.trajetoria.append(self.centro)


class SortTracker:
    def __init__(self, iou_threshold=0.25, max_age=30, min_hits=3):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.trilhas: list[Trilha] = []
        self.n_frames = 0

    def atualizar(self, deteccoes: np.ndarray) -> list[Trilha]:
        """Recebe as detecções do frame e devolve as trilhas confirmadas."""
        self.n_frames += 1
        previstas = np.array([t.prever() for t in self.trilhas]).reshape(-1, 4)

        # --- associação pelo Algoritmo Húngaro (maximiza o IoU total)
        iou = iou_matriz(deteccoes, previstas)
        pares, det_livres, trk_livres = [], set(range(len(deteccoes))), set(range(len(self.trilhas)))
        if iou.size:
            linhas, colunas = linear_sum_assignment(-iou)
            for d, t in zip(linhas, colunas):
                if iou[d, t] >= self.iou_threshold:
                    pares.append((d, t))
                    det_livres.discard(d)
                    trk_livres.discard(t)

        for d, t in pares:
            self.trilhas[t].atualizar(deteccoes[d])
        for d in det_livres:                       # detecção nova -> nova trilha
            self.trilhas.append(Trilha(deteccoes[d]))

        # remove trilhas perdidas há muito tempo
        self.trilhas = [t for t in self.trilhas if t.tempo_sem_update <= self.max_age]

        return [t for t in self.trilhas
                if t.tempo_sem_update == 0
                and (t.hit_streak >= self.min_hits or self.n_frames <= self.min_hits)]
