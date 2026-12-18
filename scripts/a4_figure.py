"""A4 report figure: pass rate by case category for V0, V1, V2 (run 1), from summary.json."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path(__file__).resolve().parents[1] / "reports" / "a4"
S = json.loads((R / "summary.json").read_text())["by_version"]
C = {"V0": "#257de0", "V1": "#f47230", "V2": "#00b894"}
NAMES = {"V0": "V0 Traditional (keyword)", "V1": "V1 AI (A3)", "V2": "V2 AI (A4)"}
cats = ["common", "rare", "difficult"]
fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=200)
w = 0.26
for i, v in enumerate(C):
    vals = [S[v]["pass_by_category_run1"][c][0] / S[v]["pass_by_category_run1"][c][1] * 100 for c in cats]
    vals.append(S[v]["pass_rate_run1_pct"])
    xs = [j + (i - 1) * w for j in range(4)]
    bars = ax.bar(xs, vals, w - 0.02, color=C[v], label=NAMES[v], edgecolor="white")
    for b, val in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.0f}", ha="center", fontsize=7.5)
n = {c: S["V0"]["pass_by_category_run1"][c][1] for c in cats}
ax.set_xticks(
    range(4),
    [f"common (n={n['common']})", f"rare (n={n['rare']})", f"difficult (n={n['difficult']})", "all (n=30)"],
)
ax.axhline(80, color="#666", lw=1, ls="--")
ax.text(3.45, 81.5, "80% target", fontsize=7.5, ha="right")
ax.set_ylabel("Pass rate, run 1 (%)")
ax.set_ylim(0, 105)
ax.spines[["top", "right"]].set_visible(False)
ax.yaxis.grid(True, color="#e5e5e5")
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
fig.tight_layout()
fig.savefig(R / "fig_a4_pass_by_category.png")
print("ok")
