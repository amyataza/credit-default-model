"""Group audit. Reports gaps; it does not claim to fix them. SEX and MARRIAGE are audit-only, never model inputs."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SEX = {1: "male", 2: "female"}
EDU = {1: "graduate school", 2: "university", 3: "high school", 4: "others"}
MARRIAGE = {1: "married", 2: "single", 3: "others"}
MIN_GROUP = 100  # smaller groups are reported but flagged: their rates are noisy


def age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, [0, 29, 39, 49, 200], labels=["under 30", "30-39", "40-49", "50+"]).astype(str)


def group_table(df: pd.DataFrame, y, p, threshold: float) -> pd.DataFrame:
    y, p = np.asarray(y).astype(bool), np.asarray(p)
    attrs = {"SEX": df["SEX"].map(SEX), "AGE": age_band(df["AGE"]), "EDUCATION": df["EDUCATION"].map(EDU), "MARRIAGE": df["MARRIAGE"].map(MARRIAGE)}
    rows = []
    for attr, col in attrs.items():
        for g in sorted(col.dropna().unique()):
            m = (col == g).to_numpy()
            flag = p[m] >= threshold
            pos, neg = y[m].sum(), (~y[m]).sum()
            rows.append({
                "attribute": attr, "group": g, "n": int(m.sum()), "small_group": bool(m.sum() < MIN_GROUP),
                "default_rate": float(y[m].mean()), "mean_score": float(p[m].mean()),
                "calibration_gap": float(p[m].mean() - y[m].mean()),
                "flagged_rate": float(flag.mean()),
                "tpr": float(flag[y[m]].mean()) if pos else float("nan"),
                "fpr": float(flag[~y[m]].mean()) if neg else float("nan"),
                "auc": float(roc_auc_score(y[m], p[m])) if pos and neg else float("nan"),
            })
    return pd.DataFrame(rows)


def gaps(table: pd.DataFrame) -> dict:
    """Largest difference between groups (groups of at least MIN_GROUP rows) on the main rates, per attribute."""
    out = {}
    for attr, g in table[~table["small_group"]].groupby("attribute"):
        out[attr] = {k: float(g[k].max() - g[k].min()) for k in ("flagged_rate", "tpr", "fpr", "calibration_gap")}
    return out
