"""Platt scaling: p = sigmoid(a * logit(score) + b), fitted on the validation scores. No torch import, so serving stays light."""
import numpy as np
from sklearn.linear_model import LogisticRegression


def platt(val_scores: np.ndarray, y_val: np.ndarray) -> LogisticRegression:
    """Two-parameter calibration fitted on the validation scores: p = sigmoid(a * logit(score) + b)."""
    z = np.log(np.clip(val_scores, 1e-6, 1 - 1e-6) / (1 - np.clip(val_scores, 1e-6, 1 - 1e-6)))[:, None]
    return LogisticRegression(C=1e6, max_iter=1000).fit(z, y_val)


def apply_platt(cal: LogisticRegression, scores: np.ndarray) -> np.ndarray:
    s = np.clip(scores, 1e-6, 1 - 1e-6)
    return cal.predict_proba(np.log(s / (1 - s))[:, None])[:, 1]
