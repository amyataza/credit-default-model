"""Turn a calibrated probability into an action by minimising expected cost, not by using 0.5.

The costs are HYPOTHETICAL. The only thing the data can say is how the best threshold moves as the ratio changes.
`ratio` = cost of approving an account that then defaults / cost of turning away or reviewing one that would have paid.
"""
import numpy as np


def cost_per_account(y, p, threshold: float, ratio: float) -> float:
    """Average cost per account in units of one wrongly flagged good customer. High risk = p >= threshold."""
    y, flag = np.asarray(y).astype(bool), np.asarray(p) >= threshold
    fn = (~flag & y).sum()  # missed defaults
    fp = (flag & ~y).sum()  # good customers flagged
    return float((fn * ratio + fp) / len(y))


def best_threshold(y, p, ratio: float, grid: int = 400) -> float:
    ts = np.unique(np.quantile(p, np.linspace(0.0, 1.0, grid)))
    costs = [cost_per_account(y, p, t, ratio) for t in ts]
    return float(ts[int(np.argmin(costs))])


def refer_band(p_val, t_high: float, share: float = 0.10) -> tuple[float, float]:
    """Accounts whose score ranks within +/- share/2 (by rank) of the threshold go to a person. `share` is hypothetical
    review capacity. Returns (low, high) score limits: below low = low risk, low..high = refer, above high = high risk."""
    p = np.sort(np.asarray(p_val))
    rank = float((p < t_high).mean())
    lo = float(np.quantile(p, max(rank - share / 2, 0.0)))
    hi = float(np.quantile(p, min(rank + share / 2, 1.0)))
    return lo, hi


def sensitivity(y, p, ratios=(3, 5, 10, 15, 20)) -> list[dict]:
    rows = []
    for r in ratios:
        t = best_threshold(y, p, r)
        rows.append({"ratio": r, "threshold": t, "flagged_share": float((np.asarray(p) >= t).mean()),
                     "cost": cost_per_account(y, p, t, r), "cost_flag_nobody": float(np.asarray(y).mean() * r),
                     "cost_flag_everybody": float(1 - np.asarray(y).mean())})
    return rows
