"""Detecção de bovinos.

Dois detectores com a mesma interface `detectar(frame) -> np.ndarray (N, 5)`
com linhas [x1, y1, x2, y2, score]:

* MOG2Detector  — clássico: subtração de fundo por Mistura de Gaussianas,
                  limpeza morfológica e extração de contornos.
* YOLODetector  — complementar: rede pré-treinada no COCO (classe "cow"),
                  usada para comparação dos resultados.
"""
from __future__ import annotations

import cv2
import numpy as np


class MOG2Detector:
    def __init__(self, history=500, var_threshold=32, detect_shadows=True,
                 warmup_frames=30, kernel=5, min_area=1500, learning_rate=0.0002):
        # Modela cada pixel do fundo como uma mistura de Gaussianas; pixels que
        # não se ajustam ao modelo são considerados primeiro plano (bovinos).
        self.subtrator = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=detect_shadows)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
        self.min_area = min_area
        # Taxa de aprendizado baixa: um bovino parado no cocho por minutos não pode
        # ser "absorvido" pelo modelo de fundo (o padrão seria 1/history).
        self.learning_rate = learning_rate
        self.warmup_frames = warmup_frames
        self.n_frames = 0
        self.ultima_mascara: np.ndarray | None = None  # exposta para visualização

    def detectar(self, frame: np.ndarray) -> np.ndarray:
        self.n_frames += 1
        blur = cv2.GaussianBlur(frame, (5, 5), 0)          # reduz ruído do sensor
        # Durante o aquecimento o fundo é aprendido rápido; depois, bem devagar.
        lr = -1 if self.n_frames <= self.warmup_frames else self.learning_rate
        fg = self.subtrator.apply(blur, learningRate=lr)

        # Sombras recebem valor 127 no MOG2: o limiar em 200 as remove.
        _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        # Abertura remove pontos isolados; fechamento preenche buracos no corpo.
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.kernel, iterations=1)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.kernel, iterations=3)
        fg = cv2.dilate(fg, self.kernel, iterations=1)
        self.ultima_mascara = fg

        if self.n_frames <= self.warmup_frames:
            return np.empty((0, 5))  # ainda aprendendo o fundo

        contornos, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        caixas = []
        for c in contornos:
            area = cv2.contourArea(c)
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            caixas.append([x, y, x + w, y + h, 1.0])
        return np.array(caixas, dtype=float).reshape(-1, 5)


class YOLODetector:
    def __init__(self, modelo="yolov8n.pt", confianca=0.35, classe=19):
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise SystemExit("Instale o ultralytics para usar o detector YOLO: "
                             "pip install ultralytics") from e
        self.modelo = YOLO(modelo)
        self.confianca = confianca
        self.classe = classe
        self.ultima_mascara = None

    def detectar(self, frame: np.ndarray) -> np.ndarray:
        r = self.modelo(frame, conf=self.confianca, classes=[self.classe], verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return np.empty((0, 5))
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()[:, None]
        return np.hstack([xyxy, conf])


def criar_detector(cfg: dict):
    tipo = cfg["tipo"].lower()
    if tipo == "mog2":
        return MOG2Detector(**cfg["mog2"])
    if tipo == "yolo":
        return YOLODetector(**cfg["yolo"])
    raise ValueError(f"Detector desconhecido: {tipo}")
