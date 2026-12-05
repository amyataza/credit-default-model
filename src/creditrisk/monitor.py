"""Drift checks: population stability index (PSI) per input and for the score. Convention: <0.10 stable, 0.10-0.25
moderate shift, >0.25 significant shift. These cut-offs are an industry rule of thumb, not a statistical test."""
import numpy as np
import pandas as pd


def psi(expected, actual, bins: int = 10) -> float:
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # near-constant input
        edges = np.array([-np.inf, np.median(expected), np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def label(value: float) -> str:
    return "stable" if value < 0.10 else "moderate shift" if value < 0.25 else "significant shift"


def drift_report(train: pd.DataFrame, new: pd.DataFrame, columns: list[str], score_train=None, score_new=None) -> pd.DataFrame:
    rows = [{"input": c, "psi": psi(train[c], new[c])} for c in columns]
    if score_train is not None and score_new is not None:
        rows.append({"input": "model score", "psi": psi(score_train, score_new)})
    df = pd.DataFrame(rows)
    df["status"] = df["psi"].map(label)
    return df.sort_values("psi", ascending=False).reset_index(drop=True)
