"""Lógica do cocho: cronômetro por animal, histerese e classificação.

Estados de cada animal:  FORA  →  NO COCHO (PARADO | COMENDO)
A entrada/saída usa histerese (N frames consecutivos) para que um animal na
borda do cocho não fique alternando de estado a cada frame.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

FORA, PARADO, COMENDO = "fora", "parado", "comendo"


@dataclass
class EstadoAnimal:
    id: int
    no_cocho: bool = False
    cont_dentro: int = 0
    cont_fora: int = 0
    frames_vistos: int = 0
    frames_cocho: int = 0
    frames_comendo: int = 0
    visitas: int = 0
    movimento: deque = field(default_factory=lambda: deque(maxlen=15))
    estado: str = FORA
    # intervalos (estado, frame_inicio, frame_fim) para a linha do tempo
    intervalos: list = field(default_factory=list)

    def _registrar(self, estado: str, frame: int) -> None:
        if self.intervalos and self.intervalos[-1][0] == estado and self.intervalos[-1][2] == frame - 1:
            self.intervalos[-1][2] = frame
        else:
            self.intervalos.append([estado, frame, frame])


class MonitorCocho:
    def __init__(self, fps: float, overlap_threshold=0.3, frames_entrada=10, frames_saida=15,
                 limiar_movimento=0.8, janela=15, min_frames_animal=30, sentido="maior"):
        self.fps = fps
        self.overlap_threshold = overlap_threshold
        self.frames_entrada = frames_entrada
        self.frames_saida = frames_saida
        self.limiar_movimento = limiar_movimento
        self.janela = janela
        self.min_frames_animal = min_frames_animal
        # "maior": comendo = movimento acima do limiar (vídeo, mastigação visível)
        # "menor": comendo = movimento abaixo do limiar (1 fps: cabeça baixa e
        #          estável no cocho; a vaca só parada olha em volta e se move)
        if sentido not in ("maior", "menor"):
            raise ValueError("sentido deve ser 'maior' ou 'menor'")
        self.sentido = sentido
        self.animais: dict[int, EstadoAnimal] = {}
        # um registro por trilha por quadro (usado na avaliação e calibração)
        self.registros: list[dict] = []

    def atualizar(self, frame_idx: int, trilhas, roi, analisador, shape,
                  timestamp_unix: int | None = None) -> dict[int, EstadoAnimal]:
        mascara = roi.mascara(shape)
        for t in trilhas:
            a = self.animais.setdefault(t.id, EstadoAnimal(t.id, movimento=deque(maxlen=self.janela)))
            a.frames_vistos += 1

            # --- histerese de entrada/saída
            fracao = roi.fracao_dentro(t.bbox, shape)
            dentro = fracao >= self.overlap_threshold
            a.cont_dentro = a.cont_dentro + 1 if dentro else 0
            a.cont_fora = a.cont_fora + 1 if not dentro else 0
            if not a.no_cocho and a.cont_dentro >= self.frames_entrada:
                a.no_cocho = True
                a.visitas += 1
            elif a.no_cocho and a.cont_fora >= self.frames_saida:
                a.no_cocho = False
                a.movimento.clear()

            # --- classificação comendo x parado pelo fluxo óptico
            mov = analisador.movimento_na_regiao(t.bbox, mascara)
            mov_medio = 0.0
            if a.no_cocho:
                a.movimento.append(mov)
                mov_medio = float(np.mean(a.movimento))
                if self.sentido == "maior":
                    comendo = mov_medio > self.limiar_movimento
                else:
                    comendo = mov_medio < self.limiar_movimento
                a.estado = COMENDO if comendo else PARADO
                a.frames_cocho += 1
                a.frames_comendo += int(comendo)
            else:
                a.estado = FORA
            a._registrar(a.estado, frame_idx)

            x1, y1, x2, y2 = t.bbox[:4]
            self.registros.append({
                "frame": frame_idx, "t_s": round(frame_idx / self.fps, 3),
                "t_unix": timestamp_unix, "id": t.id,
                "x1": round(float(x1), 1), "y1": round(float(y1), 1),
                "x2": round(float(x2), 1), "y2": round(float(y2), 1),
                "fracao_cocho": round(fracao, 3), "movimento": round(mov, 4),
                "movimento_medio": round(mov_medio, 4), "estado": a.estado,
            })
        return self.animais

    def trilhas_por_quadro(self) -> pd.DataFrame:
        return pd.DataFrame(self.registros)

    def tempo(self, frames: int) -> float:
        return frames / self.fps

    # ------------------------------------------------------------- relatórios
    def resumo(self) -> pd.DataFrame:
        linhas = []
        for a in self.animais.values():
            if a.frames_vistos < self.min_frames_animal:
                continue  # trilhas curtas costumam ser ruído/fragmentos
            linhas.append({
                "id": a.id,
                "tempo_visivel_s": round(self.tempo(a.frames_vistos), 2),
                "tempo_no_cocho_s": round(self.tempo(a.frames_cocho), 2),
                "tempo_comendo_s": round(self.tempo(a.frames_comendo), 2),
                "tempo_parado_cocho_s": round(self.tempo(a.frames_cocho - a.frames_comendo), 2),
                "visitas": a.visitas,
            })
        cols = ["id", "tempo_visivel_s", "tempo_no_cocho_s", "tempo_comendo_s",
                "tempo_parado_cocho_s", "visitas"]
        return pd.DataFrame(linhas, columns=cols).sort_values("id").reset_index(drop=True)

    def linha_do_tempo(self) -> pd.DataFrame:
        linhas = []
        for a in self.animais.values():
            if a.frames_vistos < self.min_frames_animal:
                continue
            for estado, ini, fim in a.intervalos:
                if estado == FORA:
                    continue
                linhas.append({"id": a.id, "estado": estado,
                               "inicio_s": round(ini / self.fps, 2),
                               "fim_s": round((fim + 1) / self.fps, 2)})
        return pd.DataFrame(linhas, columns=["id", "estado", "inicio_s", "fim_s"])

    def alertas(self, resumo: pd.DataFrame, fracao_media=0.5) -> pd.DataFrame:
        """Animais que comeram menos que `fracao_media` x a média do lote."""
        visitantes = resumo[resumo["tempo_no_cocho_s"] > 0]
        if visitantes.empty:
            return resumo.iloc[0:0]
        limite = fracao_media * visitantes["tempo_comendo_s"].mean()
        return resumo[resumo["tempo_comendo_s"] < limite]
