"""Drift monitoring demo. The 'shifted' batch is SYNTHETIC: a deliberate, labelled change to validation rows, to show the
check fires. The 'clean' batch is just validation rows. Writes results/drift_demo.json.   python scripts/drift_demo.py
"""
import json

import numpy as np

from creditrisk.data import BILL, PAY, PAYAMT, ROOT
from creditrisk.monitor import drift_report
from creditrisk.serving_models import load_scorer
from creditrisk.split import get_split

s = get_split()
train, val = s["train"], s["val"]
_, score = load_scorer("boosting")
cols = ["LIMIT_BAL", "AGE", *PAY, *BILL, *PAYAMT]

def shift(share: float, months: int, limit_cut: float, seed: int = 1):
    """SYNTHETIC: `share` of accounts get `months` more months late on the three latest statuses and a lower limit."""
    rng = np.random.default_rng(seed)
    b = val.copy()
    m = rng.random(len(b)) < share
    for c in PAY[:3]:
        b.loc[m, c] = b.loc[m, c] + months
    b.loc[m, "LIMIT_BAL"] = (b.loc[m, "LIMIT_BAL"] * (1 - limit_cut)).round()
    return b

scenarios = {
    "clean validation rows": val,
    "synthetic mild shift (30% of accounts, +1 month late, 20% lower limit)": shift(0.30, 1, 0.20),
    "synthetic severe shift (70% of accounts, +2 months late, 40% lower limit)": shift(0.70, 2, 0.40),
}

out = {"labelled": "the shifted batches are synthetic", "scenarios": {}}
for name, batch in scenarios.items():
    rep = drift_report(train, batch, cols, score(train), score(batch))
    out["scenarios"][name] = {"worst": rep.head(6).to_dict(orient="records"), "n_inputs_significant": int(((rep["status"] == "significant shift") & (rep["input"] != "model score")).sum()),
                              "score_psi": float(rep.loc[rep["input"] == "model score", "psi"].iloc[0])}
    print(name, "| score PSI", round(out["scenarios"][name]["score_psi"], 3), "| inputs with significant shift:", out["scenarios"][name]["n_inputs_significant"])
    print(rep.head(4).round(3).to_string(index=False))
(ROOT / "results" / "drift_demo.json").write_text(json.dumps(out, indent=2))
