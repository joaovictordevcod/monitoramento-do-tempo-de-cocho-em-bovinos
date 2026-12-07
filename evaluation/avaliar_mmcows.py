"""Avaliação do pipeline contra o ground truth do MmCows.

Ground truth usado (dataset MmCows, NeurIPS 2024):
  * labels/combined/0725/cam_3/<unix>_<hh-mm-ss>.txt — a cada 15 s, uma linha
    por vaca: "id cx cy w h" (normalizado, centro da caixa)
  * behavior_labels/individual/Cxx_0725.csv — comportamento de cada vaca a
    cada 1 s: 0 desconhecido, 1 andando, 2 em pé, 3 comendo (cabeça alta),
    4 comendo (cabeça baixa), 5 lambendo, 6 bebendo, 7 deitada

Estado real de cada vaca em cada instante anotado:
  fora    — caixa fora do polígono do cocho
  comendo — caixa no cocho e comportamento 3 ou 4
  parado  — caixa no cocho e qualquer outro comportamento

As caixas previstas (src/main.py -> *_trilhas.csv) são associadas às reais
pelo Algoritmo Húngaro (IoU). Métricas: detecção (precisão/recall), trocas de
ID, matriz de confusão do estado, tempo no cocho por vaca e curva ROC do
limiar de movimento do fluxo óptico.

    python -m evaluation.avaliar_mmcows --trilhas outputs/mmcows_cam3_mog2_trilhas.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.roi import FeederROI          # noqa: E402
from src.tracker import iou_matriz     # noqa: E402

ESTADOS = ["fora", "parado", "comendo"]
COMENDO_IDS = {3, 4}


def carregar_gt_caixas(pasta: Path, t_ini: int, t_fim: int, w: int, h: int) -> pd.DataFrame:
    linhas = []
    for arq in sorted(pasta.glob("*.txt")):
        ts = int(arq.name[:10])
        if not t_ini <= ts <= t_fim:
            continue
        for l in arq.read_text().split("\n"):
            if not l.strip():
                continue
            vaca, cx, cy, bw, bh = map(float, l.split())
            linhas.append({"t_unix": ts, "vaca": int(vaca),
                           "x1": (cx - bw / 2) * w, "y1": (cy - bh / 2) * h,
                           "x2": (cx + bw / 2) * w, "y2": (cy + bh / 2) * h})
    return pd.DataFrame(linhas)


def carregar_comportamento(pasta: Path) -> dict[int, pd.Series]:
    comp = {}
    for arq in sorted(pasta.glob("C*_*.csv")):
        df = pd.read_csv(arq)
        comp[int(arq.name[1:3])] = df.set_index("timestamp")["behavior"].astype(float)
    return comp


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trilhas", required=True, help="*_trilhas.csv gerado por src/main.py")
    p.add_argument("--rotulos", default="data/mmcows/visual/labels/combined/0725/cam_3")
    p.add_argument("--comportamento", default="data/mmcows/labels/behavior_labels/individual")
    p.add_argument("--roi", default="data/rois/mmcows_cam3.json")
    p.add_argument("--largura", type=int, default=1120)
    p.add_argument("--altura", type=int, default=700)
    p.add_argument("--iou", type=float, default=0.3, help="IoU mínimo para associar caixas")
    p.add_argument("--overlap", type=float, default=0.3, help="fração no cocho (mesma do config)")
    p.add_argument("--intervalo", type=float, default=15.0, help="segundos entre quadros anotados")
    p.add_argument("--limiar", type=float, help="limiar de movimento fixo (senão, calibra na 1ª metade)")
    p.add_argument("--sentido", choices=["maior", "menor"], default="maior",
                   help="com --limiar: comendo se movimento maior/menor que o limiar")
    a = p.parse_args()

    pred = pd.read_csv(a.trilhas)
    if pred.empty or pred["t_unix"].isna().all():
        raise SystemExit("Arquivo de trilhas sem t_unix — rode o pipeline com as imagens do MmCows.")
    pred["t_unix"] = pred["t_unix"].astype(int)
    shape = (a.altura, a.largura)
    roi = FeederROI.carregar(a.roi)
    gt = carregar_gt_caixas(Path(a.rotulos), pred["t_unix"].min(), pred["t_unix"].max(),
                            a.largura, a.altura)
    comp = carregar_comportamento(Path(a.comportamento))

    # estado real de cada vaca anotada
    gt["fracao"] = [roi.fracao_dentro(np.array(r[["x1", "y1", "x2", "y2"]], float), shape)
                    for _, r in gt.iterrows()]
    gt["comportamento"] = [comp.get(v, pd.Series(dtype=float)).get(t, np.nan)
                           for v, t in zip(gt["vaca"], gt["t_unix"])]
    gt["estado_real"] = np.where(gt["fracao"] < a.overlap, "fora",
                                 np.where(gt["comportamento"].isin(COMENDO_IDS), "comendo", "parado"))

    # ------------------------------------------------ associação por instante
    pred_por_t = dict(tuple(pred.groupby("t_unix")))
    gt["id_trilha"] = np.nan
    gt["estado_prev"] = "fora"
    gt["movimento_medio"] = np.nan
    fp_total, fp_cocho = 0, 0
    for t, g in gt.groupby("t_unix"):
        pr = pred_por_t.get(t)
        if pr is None or pr.empty:
            continue
        iou = iou_matriz(g[["x1", "y1", "x2", "y2"]].to_numpy(), pr[["x1", "y1", "x2", "y2"]].to_numpy())
        lin, col = linear_sum_assignment(-iou)
        usados = set()
        for i, j in zip(lin, col):
            if iou[i, j] >= a.iou:
                idx = g.index[i]
                gt.loc[idx, ["id_trilha", "estado_prev", "movimento_medio"]] = \
                    [pr.iloc[j]["id"], pr.iloc[j]["estado"], pr.iloc[j]["movimento_medio"]]
                usados.add(j)
        sobras = pr.iloc[[j for j in range(len(pr)) if j not in usados]]
        fp_total += len(sobras)
        fp_cocho += int((sobras["estado"] != "fora").sum())

    # ------------------------------------------------------------ detecção
    tp = gt["id_trilha"].notna().sum()
    no_cocho = gt["estado_real"] != "fora"
    print(f"Instantes anotados avaliados: {gt['t_unix'].nunique()} "
          f"(a cada {a.intervalo:.0f} s)  |  vacas anotadas: {len(gt)}")
    print("\n=== Detecção + rastreamento ===")
    print(f"Recall geral:            {tp / len(gt):.1%}")
    print(f"Recall no cocho:         {gt.loc[no_cocho, 'id_trilha'].notna().mean():.1%}")
    print(f"Precisão geral:          {tp / max(tp + fp_total, 1):.1%}")
    print(f"Falsos positivos no cocho (trilhas sem vaca real): {fp_cocho}")

    # trocas de ID: quantas vezes a trilha associada a uma vaca muda
    trocas = 0
    for _, g in gt.dropna(subset=["id_trilha"]).sort_values("t_unix").groupby("vaca"):
        ids = g["id_trilha"].to_numpy()
        trocas += int((ids[1:] != ids[:-1]).sum())
    print(f"Trocas de ID (amostradas a cada {a.intervalo:.0f} s): {trocas}")

    saida = Path(a.trilhas).with_name(Path(a.trilhas).stem.replace("_trilhas", "") + "_avaliacao")

    # --------------------------------- calibração do limiar do fluxo óptico
    # Calibra na 1ª metade do período e avalia o estado na 2ª metade, para que
    # o limiar não seja escolhido olhando os dados de teste.
    t_meio = gt["t_unix"].median()
    no_cocho_ambos = (gt["estado_real"] != "fora") & (gt["estado_prev"] != "fora")
    cal = gt[no_cocho_ambos & (gt["t_unix"] < t_meio)].dropna(subset=["movimento_medio"])
    limiar, sentido = a.limiar, a.sentido
    if limiar is None and len(cal) and cal["estado_real"].nunique() == 2:
        y = (cal["estado_real"] == "comendo").to_numpy()
        m = cal["movimento_medio"].to_numpy()
        limiares = np.unique(np.quantile(m, np.linspace(0, 1, 201)))
        tpr = np.array([(m[y] > l).mean() for l in limiares])   # regra "maior"
        fpr = np.array([(m[~y] > l).mean() for l in limiares])
        ordem = np.lexsort((tpr, fpr))
        auc = float(np.sum(np.diff(fpr[ordem]) * (tpr[ordem][1:] + tpr[ordem][:-1]) / 2))
        # Se AUC < 0,5 a relação é inversa: comer gera MENOS movimento.
        sentido = "maior" if auc >= 0.5 else "menor"
        if sentido == "menor":
            tpr, fpr, auc = 1 - tpr, 1 - fpr, 1 - auc
        bal = (tpr + 1 - fpr) / 2
        limiar = float(limiares[bal.argmax()])
        ordem = np.lexsort((tpr, fpr))
        print("\n=== Fluxo óptico: calibração comendo x parado (1ª metade, vacas no cocho) ===")
        print(f"Movimento médio — comendo: {m[y].mean():.3f}  parado: {m[~y].mean():.3f}  "
              f"(amostras: {y.sum()} comendo, {(~y).sum()} parado)")
        print(f"Regra: comendo se movimento {'>' if sentido == 'maior' else '<'} limiar")
        print(f"AUC = {auc:.3f}  |  limiar ótimo = {limiar:.3f} (acurácia balanceada {bal.max():.1%})")

        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        ax[0].plot(fpr[ordem], tpr[ordem], lw=2)
        ax[0].plot([0, 1], [0, 1], "k--", lw=1)
        ax[0].set(xlabel="taxa de falsos positivos", ylabel="taxa de verdadeiros positivos",
                  title=f"ROC comendo x parado (AUC={auc:.2f})")
        bins = np.linspace(0, np.quantile(m, 0.99), 40)
        ax[1].hist(m[y], bins, alpha=.6, label="comendo", color="#2ca02c", density=True)
        ax[1].hist(m[~y], bins, alpha=.6, label="parado", color="#ff7f0e", density=True)
        ax[1].axvline(limiar, color="k", ls="--", label=f"limiar ótimo {limiar:.2f}")
        ax[1].set(xlabel="magnitude média do fluxo (px/quadro)", ylabel="densidade",
                  title="Movimento das vacas no cocho")
        ax[1].legend()
        fig.tight_layout()
        fig.savefig(f"{saida}_roc.png", dpi=150)
        plt.close(fig)

    if limiar is not None:
        # reclassifica comendo x parado com o limiar calibrado (a histerese de
        # entrada/saída do cocho não muda)
        mask = (gt["estado_prev"] != "fora") & gt["movimento_medio"].notna()
        mov = gt.loc[mask, "movimento_medio"]
        comendo = mov > limiar if sentido == "maior" else mov < limiar
        gt.loc[mask, "estado_prev"] = np.where(comendo, "comendo", "parado")
        print(f"Aplicado: comendo se movimento {'>' if sentido == 'maior' else '<'} {limiar:.3f}")

    # ------------------------------------------------------ estado no cocho
    teste = gt[gt["t_unix"] >= t_meio]
    relevantes = teste[(teste["estado_real"] != "fora") | (teste["estado_prev"] != "fora")]
    mc = pd.crosstab(relevantes["estado_real"], relevantes["estado_prev"]).reindex(
        index=ESTADOS, columns=ESTADOS, fill_value=0)
    print("\n=== Estado na 2ª metade (teste) — linhas = real, colunas = previsto ===")
    print("(só instantes em que a vaca está no cocho no real ou no previsto)")
    print(mc.to_string())
    print(f"Acurácia do estado: {(relevantes['estado_real'] == relevantes['estado_prev']).mean():.1%}")
    for e in ["parado", "comendo"]:
        prec = mc.loc[e, e] / max(mc[e].sum(), 1)
        rec = mc.loc[e, e] / max(mc.loc[e].sum(), 1)
        print(f"  {e:8s} precisão={prec:.1%}  recall={rec:.1%}")
    ambos = relevantes[(relevantes["estado_real"] != "fora") & (relevantes["estado_prev"] != "fora")]
    if len(ambos):
        acc = (ambos["estado_real"] == ambos["estado_prev"]).mean()
        base = (ambos["estado_real"] == "comendo").mean()
        rec_c = (ambos.loc[ambos["estado_real"] == "comendo", "estado_prev"] == "comendo").mean()
        rec_p = (ambos.loc[ambos["estado_real"] == "parado", "estado_prev"] == "parado").mean()
        print(f"Comendo x parado (vaca no cocho nos dois): acurácia={acc:.1%} "
              f"| acurácia balanceada={(rec_c + rec_p) / 2:.1%}")
        print(f"  referência 'sempre comendo': acurácia={base:.1%} | balanceada=50.0%")

    # ------------------------------------------------- tempo por vaca
    por_vaca = gt.groupby("vaca").agg(
        cocho_real_s=("estado_real", lambda s: (s != "fora").sum() * a.intervalo),
        cocho_prev_s=("estado_prev", lambda s: (s != "fora").sum() * a.intervalo),
        comendo_real_s=("estado_real", lambda s: (s == "comendo").sum() * a.intervalo),
        comendo_prev_s=("estado_prev", lambda s: (s == "comendo").sum() * a.intervalo),
    )
    por_vaca = por_vaca[(por_vaca["cocho_real_s"] > 0) | (por_vaca["cocho_prev_s"] > 0)]
    por_vaca["erro_cocho_s"] = (por_vaca["cocho_prev_s"] - por_vaca["cocho_real_s"]).abs()
    por_vaca["erro_comendo_s"] = (por_vaca["comendo_prev_s"] - por_vaca["comendo_real_s"]).abs()
    print("\n=== Tempo por vaca no período inteiro (amostrado a cada "
          f"{a.intervalo:.0f} s) ===")
    print(por_vaca.astype(int).to_string())
    print(f"Erro absoluto médio — no cocho: {por_vaca['erro_cocho_s'].mean():.0f} s | "
          f"comendo: {por_vaca['erro_comendo_s'].mean():.0f} s")
    if len(por_vaca) > 2 and por_vaca["cocho_prev_s"].std() > 0:
        r = np.corrcoef(por_vaca["cocho_real_s"], por_vaca["cocho_prev_s"])[0, 1]
        print(f"Correlação real x previsto (tempo no cocho): r = {r:.2f}")

        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(por_vaca["cocho_real_s"] / 60, por_vaca["cocho_prev_s"] / 60)
        for v, row in por_vaca.iterrows():
            ax.annotate(f"C{v:02d}", (row["cocho_real_s"] / 60, row["cocho_prev_s"] / 60),
                        textcoords="offset points", xytext=(4, 4), fontsize=8)
        lim = max(por_vaca[["cocho_real_s", "cocho_prev_s"]].max()) / 60 * 1.05
        ax.plot([0, lim], [0, lim], "k--", lw=1)
        ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="real (min)", ylabel="previsto (min)",
               title=f"Tempo no cocho por vaca (r = {r:.2f})")
        fig.tight_layout()
        fig.savefig(f"{saida}_tempo_por_vaca.png", dpi=150)
        plt.close(fig)

    # matriz de confusão em figura
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(mc.to_numpy(), cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, mc.iat[i, j], ha="center", va="center")
    ax.set_xticks(range(3), ESTADOS)
    ax.set_yticks(range(3), ESTADOS)
    ax.set(xlabel="previsto", ylabel="real", title="Estado no cocho (teste)")
    fig.tight_layout()
    fig.savefig(f"{saida}_confusao.png", dpi=150)
    plt.close(fig)

    gt.to_csv(f"{saida}_detalhado.csv", index=False)
    por_vaca.to_csv(f"{saida}_por_vaca.csv")
    print(f"\nArquivos salvos com prefixo {saida}_")


if __name__ == "__main__":
    main()
