"""Fontes de quadros: vídeo, webcam, pasta de imagens ou zip de imagens.

Datasets como o MmCows fornecem sequências de imagens (1 por segundo) em vez
de vídeo. Esta classe esconde a diferença: o resto do pipeline só recebe
quadros BGR e o instante de cada um.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import cv2
import numpy as np

EXTENSOES = (".jpg", ".jpeg", ".png", ".bmp")
FLAGS_REDUCAO = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2,
                 4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8}


def _timestamp_unix(nome: str) -> int | None:
    """Extrai um timestamp Unix do nome do arquivo (ex.: 1690304400_12-00-00.jpg)."""
    m = re.match(r"(\d{10})", Path(nome).name)
    return int(m.group(1)) if m else None


class FonteQuadros:
    """Itera sobre (quadro, nome) e permite acesso aleatório com `ler(i)`.

    reducao: decodifica JPEG já reduzido (2, 4 ou 8x) — muito mais rápido para
             imagens 4.5k do que decodificar e redimensionar depois.
    fps:     obrigatório para sequências de imagens (vídeo informa o próprio).
    """

    def __init__(self, origem: str, fps: float | None = None, reducao: int = 1):
        self.origem = str(origem)
        self.reducao = reducao
        self._cap = None
        self._zip = None
        self._nomes: list[str] = []
        caminho = Path(self.origem)

        if caminho.is_dir():
            self.tipo = "pasta"
            self._nomes = sorted(str(p) for p in caminho.iterdir()
                                 if p.suffix.lower() in EXTENSOES)
        elif caminho.suffix.lower() == ".zip":
            self.tipo = "zip"
            self._zip = zipfile.ZipFile(caminho)
            self._nomes = sorted(n for n in self._zip.namelist()
                                 if n.lower().endswith(EXTENSOES))
        else:
            self.tipo = "video"
            self._cap = cv2.VideoCapture(int(self.origem) if self.origem.isdigit() else self.origem)
            if not self._cap.isOpened():
                raise SystemExit(f"Não foi possível abrir: {self.origem}")
            fps = self._cap.get(cv2.CAP_PROP_FPS) or fps

        if self.tipo != "video" and not self._nomes:
            raise SystemExit(f"Nenhuma imagem encontrada em {self.origem}")
        self.fps = float(fps or 30.0)
        self._i = 0

    def __len__(self) -> int:
        if self.tipo == "video":
            return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return len(self._nomes)

    def nome(self, i: int) -> str:
        return Path(self._nomes[i]).name if self._nomes else f"frame_{i:06d}"

    def timestamp_unix(self, i: int) -> int | None:
        return _timestamp_unix(self._nomes[i]) if self._nomes else None

    def _decodificar(self, i: int) -> np.ndarray:
        flag = FLAGS_REDUCAO.get(self.reducao, cv2.IMREAD_COLOR)
        if self.tipo == "zip":
            buf = np.frombuffer(self._zip.read(self._nomes[i]), np.uint8)
            return cv2.imdecode(buf, flag)
        return cv2.imread(self._nomes[i], flag)

    def _reduzir_video(self, frame):
        if self.reducao > 1:
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (w // self.reducao, h // self.reducao),
                               interpolation=cv2.INTER_AREA)
        return frame

    def ler(self, i: int) -> np.ndarray | None:
        """Acesso aleatório (usado para estimar o fundo pela mediana)."""
        if self.tipo == "video":
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = self._cap.read()
            return self._reduzir_video(frame) if ok else None
        return self._decodificar(i)

    def reiniciar(self) -> None:
        self.posicionar(0)

    def posicionar(self, i: int) -> None:
        """Faz o próximo `proximo()` devolver o quadro i."""
        self._i = i
        if self.tipo == "video":
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, i)

    def proximo(self) -> np.ndarray | None:
        if self.tipo == "video":
            ok, frame = self._cap.read()
            frame = self._reduzir_video(frame) if ok else None
        elif self._i < len(self._nomes):
            frame = self._decodificar(self._i)
        else:
            frame = None
        self._i += 1
        return frame

    def fechar(self) -> None:
        if self._cap is not None:
            self._cap.release()
        if self._zip is not None:
            self._zip.close()


def fundo_por_mediana(fonte: FonteQuadros, n_amostras: int, preparar) -> np.ndarray:
    """Estima o fundo vazio pela mediana temporal de quadros espalhados no tempo.

    Cada pixel fica com o valor mais frequente ao longo da sequência; como os
    bovinos se movem, na maior parte do tempo aquele pixel mostra o fundo.
    Resolve o caso em que já há animais na cena desde o primeiro quadro.
    """
    total = len(fonte)
    indices = np.linspace(0, max(total - 1, 0), n_amostras).astype(int)
    quadros = [preparar(q) for q in (fonte.ler(int(i)) for i in indices) if q is not None]
    fonte.reiniciar()
    return np.median(np.stack(quadros), axis=0).astype(np.uint8)
