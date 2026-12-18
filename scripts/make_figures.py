"""Figures for the report from reports/eval/*.json (static PNG)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path(__file__).resolve().parents[1] / "reports"
S = json.loads((R / "eval/summary.json").read_text())["summary"]
SUP = json.loads((R / "eval/supplementary.json").read_text())
C = {"conventional": "#257de0", "synonym": "#f47230", "embedding": "#00b894", "hybrid": "#f2a600"}
NAMES = {
    "conventional": "Conventional (CKAN defaults)",
    "synonym": "Synonym baseline",
    "embedding": "Embedding only",
    "hybrid": "Hybrid (AI-augmented)",
}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#888",
        "axes.labelcolor": "#333",
        "xtick.color": "#333",
        "ytick.color": "#333",
    }
)


def grouped(ax, cats, series, ylabel):
    w = 0.8 / len(series)
    for i, (m, vals) in enumerate(series.items()):
        xs = [j + (i - (len(series) - 1) / 2) * w for j in range(len(cats))]
        bars = ax.bar(xs, vals, w - 0.02, color=C[m], label=NAMES[m], edgecolor="white", linewidth=1)
        for b, v in zip(bars, vals, strict=True):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 0.01,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#333",
            )
    ax.set_xticks(range(len(cats)), cats)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.08)
    ax.yaxis.grid(True, color="#e5e5e5")
    ax.set_axisbelow(True)


fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=200)
metrics = [("ndcg10", "nDCG@10"), ("p5", "P@5"), ("mrr10", "MRR@10"), ("recall10", "Recall@10")]
grouped(
    ax,
    [m[1] for m in metrics],
    {m: [S[m][k] for k, _ in metrics] for m in C},
    "Score (test split, 87 ranked queries)",
)
ax.legend(frameon=False, ncol=2, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(R / "figures/fig_overall_metrics.png")

groups = ["exact", "paraphrase", "filtered", "identifier", "rare"]
fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=200)
labels = [f"{g}\n(n={S['hybrid']['by_group'][g]['n']})" for g in groups]
grouped(ax, labels, {m: [S[m]["by_group"][g]["ndcg10"] for g in groups] for m in C}, "nDCG@10 by query group")
ax.legend(frameon=False, ncol=2, fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(R / "figures/fig_by_group.png")

ts = SUP["threshold_sensitivity_test"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.5, 3.0), dpi=200)
th = [t["threshold"] for t in ts]
a1.plot(th, [t["ndcg10"] for t in ts], color=C["hybrid"], lw=2, marker="o", ms=5)
a1.axhline(S["conventional"]["ndcg10"], color=C["conventional"], lw=1.5, ls="--")
a1.text(th[0], S["conventional"]["ndcg10"] + 0.01, "conventional", color="#333", fontsize=8)
a1.axvline(0.55, color="#999", lw=1, ls=":")
a1.text(0.552, 0.47, "chosen (dev)", fontsize=8, color="#333")
a1.set_ylim(0.4, 0.75)
a1.set_xlabel("Confidence threshold")
a1.set_ylabel("Hybrid nDCG@10")
a1.yaxis.grid(True, color="#e5e5e5")
a2.bar([str(x) for x in th], [t["no_answer_with_results"] for t in ts], color=C["hybrid"], edgecolor="white")
a2.set_xlabel("Confidence threshold")
a2.set_ylabel("No-answer queries with results (of 7)")
a2.set_ylim(0, 7)
a2.yaxis.grid(True, color="#e5e5e5")
a2.set_axisbelow(True)
fig.tight_layout()
fig.savefig(R / "figures/fig_threshold.png")
print("ok")
