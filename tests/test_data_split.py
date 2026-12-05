import numpy as np

from creditrisk.data import TARGET, clean, load_raw
from creditrisk.features import FeatureBuilder, numeric_frame
from creditrisk.split import get_split


def test_raw_shape_and_columns():
    df = load_raw()
    assert df.shape == (30000, 24)
    assert "PAY_1" in df.columns and "PAY_0" not in df.columns
    assert df.isna().sum().sum() == 0


def test_cleaning_rules_and_counts():
    df, log = clean(load_raw())
    assert log["duplicates_dropped"] == 35 and log["rows_out"] == 29965
    assert set(df["EDUCATION"]) == {1, 2, 3, 4}
    assert set(df["MARRIAGE"]) == {1, 2, 3}
    assert {-2, 0} <= set(df["PAY_1"])  # undefined codes are kept, not recoded


def test_split_is_frozen_stratified_and_disjoint():
    s = get_split(include_test_labels=True)
    sizes = {k: len(v) for k, v in s.items()}
    assert sizes == {"train": 17979, "val": 5993, "test": 5993}
    rates = [s[k][TARGET].mean() for k in s]
    assert max(rates) - min(rates) < 0.002
    again = get_split(include_test_labels=True)
    assert all(s[k].equals(again[k]) for k in s)


def test_test_labels_hidden_by_default():
    assert TARGET not in get_split()["test"].columns


def test_features_exclude_protected_attributes_and_are_finite():
    s = get_split()
    fb = FeatureBuilder().fit(s["train"])
    assert not any(c in {"SEX", "MARRIAGE"} for c in fb.columns)
    assert not any(n.startswith(("SEX", "MARRIAGE")) for n in fb.tabular_names())
    for part in s.values():
        assert np.isfinite(fb.tabular(part)).all()


def test_fitted_on_train_only():
    s = get_split()
    fb = FeatureBuilder().fit(s["train"])
    z = fb.numbers(s["train"])
    assert np.allclose(z.mean(axis=0), 0, atol=1e-3)  # train is centred; val/test are not forced to be


def test_row_features_do_not_depend_on_other_rows():
    """Inference one row at a time must give the same features as in a batch (no train/serve skew)."""
    s = get_split()
    fb = FeatureBuilder().fit(s["train"])
    batch = fb.tabular(s["val"].head(20))
    single = np.vstack([fb.tabular(s["val"].iloc[[i]]) for i in range(20)])
    assert np.allclose(batch, single, atol=1e-6)
    assert numeric_frame(s["val"].head(5)).shape[0] == 5
