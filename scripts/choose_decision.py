"""Choose thresholds and the refer band on the VALIDATION set only. Writes results/decisions.json.   python scripts/choose_decision.py

Hypothetical inputs: cost ratio 10:1 (missed default vs wrongly flagged good customer) and a 10% human-review capacity.
"""
import json

import numpy as np

from creditrisk import decision
from creditrisk.data import ROOT, TARGET
from creditrisk.split import get_split
from creditrisk.serving_models import load_scorer

BASE_RATIO, REVIEW_SHARE = 10, 0.10
val = get_split()["val"]
y = val[TARGET].to_numpy()
res = json.loads((ROOT / "results" / "validation.json").read_text())
out = {"base_ratio": BASE_RATIO, "review_share": REVIEW_SHARE, "labelled": "hypothetical costs; thresholds chosen on validation", "families": {}}
for fam in ("logistic", "boosting", "mlp"):
    seed = res["families"]["mlp"]["served_seed"] if fam == "mlp" else None
    _, scorer = load_scorer(fam, seed)
    p = scorer(val)
    t = decision.best_threshold(y, p, BASE_RATIO)
    lo, hi = decision.refer_band(p, t, REVIEW_SHARE)
    out["families"][fam] = {"threshold": t, "refer_low": lo, "refer_high": hi,
                            "val_cost_at_threshold": decision.cost_per_account(y, p, t, BASE_RATIO),
                            "val_cost_at_0.5": decision.cost_per_account(y, p, 0.5, BASE_RATIO),
                            "sensitivity": decision.sensitivity(y, p)}
    print(fam, round(t, 3), round(out["families"][fam]["val_cost_at_threshold"], 4), "vs 0.5:", round(out["families"][fam]["val_cost_at_0.5"], 4))
(ROOT / "results" / "decisions.json").write_text(json.dumps(out, indent=2))
