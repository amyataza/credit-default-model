"""Cost of simple reference policies vs the model, on the VALIDATION set (descriptive; no test labels).
Writes results/reference_policies.json.   python scripts/reference_policies.py
Costs are in units of one wrongly flagged good customer, with the hypothetical 10:1 ratio.
"""
import json

import numpy as np

from creditrisk import decision
from creditrisk.data import ROOT, TARGET
from creditrisk.serving_models import load_scorer
from creditrisk.split import get_split

val = get_split()["val"]
y = val[TARGET].to_numpy()
dec = json.loads((ROOT / "results" / "decisions.json").read_text())
r = dec["base_ratio"]
_, score = load_scorer("boosting")
p = score(val)
t = dec["families"]["boosting"]["threshold"]
policies = {
    "flag nobody": np.zeros(len(y), bool),
    "flag everybody": np.ones(len(y), bool),
    "rule: flag if last payment is 1+ months late": (val["PAY_1"] >= 1).to_numpy(),
    "rule: flag if any of last 6 months is late": (val[[f"PAY_{i}" for i in range(1, 7)]] >= 1).any(axis=1).to_numpy(),
    "model at cost-optimal threshold": p >= t,
}
out = {"ratio": r, "labelled": "hypothetical cost ratio; validation set", "policies": {}}
for name, flag in policies.items():
    fn, fp = int((~flag & y.astype(bool)).sum()), int((flag & ~y.astype(bool)).sum())
    out["policies"][name] = {"flagged_share": float(flag.mean()), "missed_defaults": fn, "good_customers_flagged": fp, "cost_per_account": float((fn * r + fp) / len(y))}
    print(f"{name:48s} flagged {flag.mean():.3f}  cost {out['policies'][name]['cost_per_account']:.3f}")
(ROOT / "results" / "reference_policies.json").write_text(json.dumps(out, indent=2))
