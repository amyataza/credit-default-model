"""Metrics and bootstrap intervals. Everything here is computed from labels and scores only."""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def ks_stat(y, p) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    y, p = np.asarray(y), np.asarray(p)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def score_all(y, p) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "ks": ks_stat(y, p),
        "brier": float(brier_score_loss(y, p)),
        "ece": ece(y, p),
    }


def bootstrap_ci(y, scores: dict[str, np.ndarray], fn=roc_auc_score, n: int = 1000, seed: int = 0) -> dict:
    """95% percentile intervals for fn(y, p) per model, plus every pairwise difference, on the SAME resamples."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    names = list(scores)
    draws = {k: [] for k in names}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        for k in names:
            draws[k].append(fn(y[idx], np.asarray(scores[k])[idx]))
    arr = {k: np.array(v) for k, v in draws.items()}
    out = {"models": {k: {"mean": float(fn(y, scores[k])), "lo": float(np.percentile(a, 2.5)), "hi": float(np.percentile(a, 97.5))} for k, a in arr.items()}, "differences": {}}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = arr[a] - arr[b]
            out["differences"][f"{a} - {b}"] = {"mean": float(d.mean()), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}
    return out
