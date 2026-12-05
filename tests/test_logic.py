import numpy as np

from creditrisk import decision
from creditrisk.fairness import group_table
from creditrisk.metrics import bootstrap_ci, ece, ks_stat
from creditrisk.monitor import psi


def test_threshold_matches_theory_when_scores_are_calibrated():
    """With calibrated probabilities the cost-minimising threshold is 1 / (1 + ratio)."""
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 60000)
    y = rng.random(60000) < p
    for ratio in (3, 10):
        assert abs(decision.best_threshold(y, p, ratio) - 1 / (1 + ratio)) < 0.02


def test_cost_arithmetic():
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.2, 0.8, 0.1, 0.1])
    # threshold 0.5 flags indices 0 and 2: one miss (idx 1) costs 10, one good flagged (idx 2) costs 1 -> 11 / 5
    assert decision.cost_per_account(y, p, 0.5, 10) == 11 / 5


def test_refer_band_brackets_threshold():
    p = np.linspace(0, 1, 1000)
    lo, hi = decision.refer_band(p, 0.5, 0.10)
    assert lo < 0.5 < hi and abs((hi - lo) - 0.10) < 0.01


def test_metrics_sane():
    y = np.array([0, 0, 1, 1])
    assert ks_stat(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert ece(np.array([0, 1]), np.array([0.0, 1.0])) == 0.0


def test_bootstrap_differences_use_same_resamples():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    good = y * 0.6 + rng.random(500) * 0.4
    r = bootstrap_ci(y, {"good": good, "random": rng.random(500)}, n=200)
    assert r["differences"]["good - random"]["lo"] > 0


def test_psi_zero_for_same_and_large_for_shift():
    rng = np.random.default_rng(2)
    a = rng.normal(0, 1, 5000)
    assert psi(a, a) < 1e-6
    assert psi(a, rng.normal(2, 1, 5000)) > 0.25


def test_group_table_flags_small_groups():
    import pandas as pd
    df = pd.DataFrame({"SEX": [1] * 150 + [2] * 20, "AGE": [30] * 170, "EDUCATION": [1] * 170, "MARRIAGE": [1] * 170})
    rng = np.random.default_rng(3)
    y, p = rng.integers(0, 2, 170), rng.random(170)
    t = group_table(df, y, p, 0.5)
    assert bool(t[(t.attribute == "SEX") & (t.group == "female")]["small_group"].iloc[0]) is True
