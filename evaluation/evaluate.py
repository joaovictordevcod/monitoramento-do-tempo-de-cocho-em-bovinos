"""Avaliação quantitativa contra anotação manual (ground truth).

Ground truth (CSV), um intervalo por linha — anote assistindo ao vídeo:
    animal,estado,inicio_s,fim_s
    A1,comendo,3.0,12.5
    A1,parado,12.5,15.0

Predição: o arquivo *_linha_do_tempo.csv gerado por src/main.py.

Mapa opcional (CSV) ligando cada animal real aos IDs do tracker (o mesmo boi
pode receber vários IDs se o rastreamento se perder):
    animal,ids
    A1,3;7

Métricas:
  * MAE da contagem de animais no cocho / comendo ao longo do tempo (sem mapa)
  * erro do tempo total no cocho e comendo (sem mapa)
  * por animal (com mapa): erro de tempo, trocas de ID e acurácia do estado

    python -m evaluation.evaluate --gt data/ground_truth/x_gt.csv \
        --pred outputs/x_mog2_linha_do_tempo.csv [--mapa data/ground_truth/x_mapa.csv]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

PASSO = 0.1  # resolução temporal da avaliação (s)


def serie(intervalos: pd.DataFrame, eixo: np.ndarray, estado: str | None = None) -> np.ndarray:
    """Vetor binário: 1 nos instantes cobertos pelos intervalos (de um estado)."""
    v = np.zeros_like(eixo, dtype=bool)
    if estado:
        intervalos = intervalos[intervalos["estado"] == estado]
    for ini, fim in zip(intervalos["inicio_s"], intervalos["fim_s"]):
        v |= (eixo >= ini) & (eixo < fim)
    return v


def contagem(df: pd.DataFrame, chave: str, eixo: np.ndarray, estado=None) -> np.ndarray:
    return sum((serie(g, eixo, estado).astype(int) for _, g in df.groupby(chave)),
               np.zeros_like(eixo, dtype=int))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gt", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--mapa")
    a = p.parse_args()

    gt = pd.read_csv(a.gt)
    pred = pd.read_csv(a.pred)
    fim = max(gt["fim_s"].max(), pred["fim_s"].max() if not pred.empty else 0)
    eixo = np.arange(0, fim + PASSO, PASSO)

    print("=== Métricas agregadas (não dependem de identidade) ===")
    for rotulo, estado in [("no cocho", None), ("comendo", "comendo")]:
        c_gt = contagem(gt, "animal", eixo, estado)
        c_pr = contagem(pred, "id", eixo, estado)
        print(f"MAE nº de animais {rotulo:9s}: {np.abs(c_gt - c_pr).mean():.3f}")
        t_gt, t_pr = c_gt.sum() * PASSO, c_pr.sum() * PASSO
        print(f"Tempo total {rotulo:9s}: real={t_gt:7.1f}s  previsto={t_pr:7.1f}s  "
              f"erro={100 * (t_pr - t_gt) / max(t_gt, 1e-9):+.1f}%")

    if not a.mapa:
        print("\n(Forneça --mapa para métricas por animal.)")
        return

    mapa = pd.read_csv(a.mapa)
    print("\n=== Métricas por animal ===")
    linhas = []
    for _, m in mapa.iterrows():
        ids = [int(i) for i in str(m["ids"]).split(";") if i.strip()]
        g = gt[gt["animal"] == m["animal"]]
        pr = pred[pred["id"].isin(ids)]
        # estado em cada instante: 0 = fora, 1 = parado, 2 = comendo
        est_gt = serie(g, eixo) + serie(g, eixo, "comendo").astype(int)
        est_pr = serie(pr, eixo) + serie(pr, eixo, "comendo").astype(int)
        linhas.append({
            "animal": m["animal"],
            "ids": ";".join(map(str, ids)),
            "trocas_id": max(len(ids) - 1, 0),
            "cocho_real_s": serie(g, eixo).sum() * PASSO,
            "cocho_prev_s": serie(pr, eixo).sum() * PASSO,
            "comendo_real_s": serie(g, eixo, "comendo").sum() * PASSO,
            "comendo_prev_s": serie(pr, eixo, "comendo").sum() * PASSO,
            "acuracia_estado": (est_gt == est_pr).mean(),
        })
    r = pd.DataFrame(linhas).round(2)
    r["erro_cocho_s"] = (r["cocho_prev_s"] - r["cocho_real_s"]).abs().round(2)
    r["erro_comendo_s"] = (r["comendo_prev_s"] - r["comendo_real_s"]).abs().round(2)
    print(r.to_string(index=False))
    print(f"\nErro absoluto médio — no cocho: {r['erro_cocho_s'].mean():.2f}s | "
          f"comendo: {r['erro_comendo_s'].mean():.2f}s")
    print(f"Total de trocas de ID: {r['trocas_id'].sum()}")
    print(f"Acurácia média do estado (fora/parado/comendo): {r['acuracia_estado'].mean():.1%}")


if __name__ == "__main__":
    main()
