"""Figures for the README, drawn from the saved results (and validation data for the calibration curve). No test labels read.
Writes docs/results.png.   python scripts/make_figures.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from creditrisk.data import ROOT, TARGET
from creditrisk.serving_models import load_scorer
from creditrisk.split import get_split

test = json.loads((ROOT / "results" / "test_results.json").read_text())
ref = json.loads((ROOT / "results" / "reference_policies.json").read_text())
names = {"logistic": "Logistic\nregression", "boosting": "Gradient\nboosting", "mlp": "PyTorch\nMLP"}
ink, accent, grey = "#1b2430", "#2f4a8a", "#9aa4b2"
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))

m = test["bootstrap_auc"]["models"]
for i, k in enumerate(names):
    ax[0].errorbar(i, m[k]["mean"], yerr=[[m[k]["mean"] - m[k]["lo"]], [m[k]["hi"] - m[k]["mean"]]], fmt="o", color=accent, capsize=5, markersize=7)
    ax[0].text(i, m[k]["hi"] + 0.003, f'{m[k]["mean"]:.3f}', ha="center", color=ink, fontsize=9)
ax[0].set_xticks(range(3), [names[k] for k in names])
ax[0].set_xlim(-0.5, 2.5)
ax[0].set_ylim(0.74, 0.82)
ax[0].set_ylabel("ROC-AUC on the held-out test set")
ax[0].set_title("Accuracy with 95% intervals\n(boosting vs PyTorch: the gap is within noise)", fontsize=10, loc="left")

val = get_split()["val"]
y = val[TARGET].to_numpy()
_, score = load_scorer("boosting")
p = score(val)
bins = np.quantile(p, np.linspace(0, 1, 11))
idx = np.clip(np.digitize(p, bins[1:-1]), 0, 9)
xs = [p[idx == b].mean() for b in range(10)]
ys = [y[idx == b].mean() for b in range(10)]
ax[1].plot([0, 0.9], [0, 0.9], color=grey, linestyle="--", label="perfect")
ax[1].plot(xs, ys, "o-", color=accent, label="boosting, calibrated")
ax[1].set_xlabel("Predicted probability of default")
ax[1].set_ylabel("Observed default rate")
ax[1].set_title("Calibration (validation set, 10 equal groups)", fontsize=10, loc="left")
ax[1].legend(frameon=False, loc="upper left")

pol = ref["policies"]
labels = ["flag\nnobody", "flag\neverybody", "rule:\nlast month\nlate", "rule:\nany month\nlate", "model"]
vals = [pol[k]["cost_per_account"] for k in pol]
bars = ax[2].bar(labels, vals, color=[grey] * 4 + [accent])
for b, v in zip(bars, vals):
    ax[2].text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", fontsize=9, color=ink)
ax[2].set_ylabel("Cost per account (hypothetical 10:1)")
ax[2].set_title("Cost against simple policies (validation set)", fontsize=10, loc="left")
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
    a.tick_params(labelsize=8)
fig.tight_layout()
fig.savefig(ROOT / "docs" / "results.png", dpi=140)
print("saved docs/results.png")
