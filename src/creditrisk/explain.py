"""Reason codes by occlusion: how much would the risk fall if one group of inputs looked typical?

Model-agnostic: it only needs a function from a DataFrame to a calibrated probability, so it works the same for the
logistic, boosting and neural models. Indicative, not an adverse-action notice.
"""
import numpy as np
import pandas as pd

from .data import BILL, PAY, PAYAMT

GROUPS = {
    "repayment history": PAY,
    "bill amounts": BILL,
    "payment amounts": PAYAMT,
    "credit limit": ["LIMIT_BAL"],
    "age": ["AGE"],
    "education": ["EDUCATION"],
}


def typical_row(train: pd.DataFrame) -> dict:
    """Median of each input in the training rows (the mode for the coded columns, which are integers)."""
    return {c: train[c].median() if c not in PAY + ["EDUCATION"] else train[c].mode().iloc[0] for g in GROUPS.values() for c in g}


def reasons(score_fn, row: pd.DataFrame, typical: dict, top: int = 3) -> list[dict]:
    """score_fn(DataFrame) -> probability array. Returns the groups that raise this account's risk the most."""
    base = float(score_fn(row)[0])
    out = []
    for name, cols in GROUPS.items():
        alt = row.copy()
        for c in cols:
            alt[c] = typical[c]
        drop = base - float(score_fn(alt)[0])
        out.append({"factor": name, "risk_points": float(drop * 100)})
    out = [r for r in sorted(out, key=lambda r: -r["risk_points"]) if r["risk_points"] > 0.5]
    return out[:top]
