"""Accuracy cost of leaving SEX and MARRIAGE out of the model, measured on the VALIDATION set. Writes results/ablation.json.

Uses each family's already-chosen hyper-parameters, so the only change is two extra one-hot inputs.
"""
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from creditrisk import models as M
from creditrisk.data import ROOT, TARGET
from creditrisk.features import FeatureBuilder
from creditrisk.split import get_split

s = get_split()
fb = FeatureBuilder().fit(s["train"])
res = json.loads((ROOT / "results" / "validation.json").read_text())
ytr, yva = s["train"][TARGET].to_numpy(), s["val"][TARGET].to_numpy()


def extra(df):
    return np.column_stack([(df["SEX"] == 2), (df["MARRIAGE"] == 1), (df["MARRIAGE"] == 2)]).astype(np.float32)


out = {}
for fam, fit in (("logistic", M.fit_logistic), ("boosting", M.fit_boosting)):
    p = res["families"][fam]["best_params"]
    base = roc_auc_score(yva, fit(fb.tabular(s["train"]), ytr, p).predict_proba(fb.tabular(s["val"]))[:, 1])
    Xtr, Xva = np.hstack([fb.tabular(s["train"]), extra(s["train"])]), np.hstack([fb.tabular(s["val"]), extra(s["val"])])
    withp = roc_auc_score(yva, fit(Xtr, ytr, p).predict_proba(Xva)[:, 1])
    out[fam] = {"val_auc_without": float(base), "val_auc_with_sex_marriage": float(withp), "difference": float(withp - base)}
    print(fam, out[fam])
(ROOT / "results" / "ablation.json").write_text(json.dumps(out, indent=2))
