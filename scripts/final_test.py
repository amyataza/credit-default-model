"""The one and only place test labels are read. Run ONCE, after every choice is made.   python scripts/final_test.py

Refuses to run if results/test_results.json already exists: delete it deliberately if you really mean to score again,
and say so in the README (a second look at the test set is no longer a clean test).
"""
import json
import sys

import numpy as np
import pandas as pd

from creditrisk import decision
from creditrisk.data import ROOT, TARGET
from creditrisk.fairness import gaps, group_table
from creditrisk.metrics import bootstrap_ci, score_all
from creditrisk.serving_models import load_scorer
from creditrisk.split import get_split

OUT = ROOT / "results" / "test_results.json"
if OUT.exists():
    sys.exit(f"{OUT.name} exists: the test set has already been scored. See the docstring before deleting it.")

test = get_split(include_test_labels=True)["test"]
y = test[TARGET].to_numpy()
val = json.loads((ROOT / "results" / "validation.json").read_text())
dec = json.loads((ROOT / "results" / "decisions.json").read_text())
served_seed = val["families"]["mlp"]["served_seed"]
SERVED = max(("logistic", "boosting", "mlp"), key=lambda f: val["validation_metrics"][f]["calibrated"]["roc_auc"])  # chosen on validation

scores, out = {}, {"n_test": int(len(y)), "default_rate": float(y.mean()), "served_family": SERVED, "families": {}}
for fam in ("logistic", "boosting", "mlp"):
    raw, cal = load_scorer(fam, served_seed if fam == "mlp" else None)
    scores[fam] = cal(test)
    out["families"][fam] = {"raw": score_all(y, raw(test)), "calibrated": score_all(y, scores[fam])}

seed_auc = []
for sd in range(5):  # every PyTorch seed, so the spread is on record and the picked seed is not the only number shown
    _, cal = load_scorer("mlp", sd)
    seed_auc.append(score_all(y, cal(test))["roc_auc"])
out["mlp_seeds_test_auc"] = seed_auc
out["mlp_seeds_test_auc_mean"], out["mlp_seeds_test_auc_sd"] = float(np.mean(seed_auc)), float(np.std(seed_auc))

out["bootstrap_auc"] = bootstrap_ci(y, scores)
for fam in scores:
    d = dec["families"][fam]
    out["families"][fam]["decision"] = {
        "threshold_from_validation": d["threshold"],
        "test_cost_at_threshold": decision.cost_per_account(y, scores[fam], d["threshold"], dec["base_ratio"]),
        "test_cost_at_0.5": decision.cost_per_account(y, scores[fam], 0.5, dec["base_ratio"]),
        "flagged_share": float((scores[fam] >= d["threshold"]).mean()),
    }
r = dec["base_ratio"]
out["cost_flag_nobody"], out["cost_flag_everybody"] = float(y.mean() * r), float(1 - y.mean())
out["sensitivity_test"] = [
    {"ratio": s["ratio"], "threshold": s["threshold"], "test_cost": decision.cost_per_account(y, scores[SERVED], s["threshold"], s["ratio"])}
    for s in dec["families"][SERVED]["sensitivity"]
]
d = dec["families"][SERVED]
band = np.where(scores[SERVED] < d["refer_low"], "low risk", np.where(scores[SERVED] < d["refer_high"], "refer", "high risk"))
out["bands"] = {b: {"share": float((band == b).mean()), "default_rate": float(y[band == b].mean()) if (band == b).any() else None} for b in ("low risk", "refer", "high risk")}

table = group_table(test, y, scores[SERVED], d["threshold"])
out["fairness"] = {"served_family": SERVED, "table": table.to_dict(orient="records"), "gaps": gaps(table)}
OUT.write_text(json.dumps(out, indent=2))
for fam, m in out["families"].items():
    print(fam, {k: round(v, 4) for k, v in m["calibrated"].items()}, "cost", round(m["decision"]["test_cost_at_threshold"], 4))
print("served:", SERVED, "| bands:", {k: (round(v["share"], 3), round(v["default_rate"], 3)) for k, v in out["bands"].items()})
