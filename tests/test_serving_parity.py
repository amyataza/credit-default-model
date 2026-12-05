"""The served path (ONNX, saved pipeline) must give the same numbers as the training path, and row by row as in a batch."""
import numpy as np

from creditrisk.serve import INPUT_COLUMNS, Scorer
from creditrisk.serving_models import load_scorer
from creditrisk.split import get_split


def test_onnx_matches_torch_and_boosting_matches_training_path():
    val = get_split()["val"].head(200)
    sc = Scorer()
    _, torch_scorer = load_scorer("mlp", 4)
    assert np.abs(torch_scorer(val) - sc.mlp_proba(val)).max() < 1e-5
    _, boost_scorer = load_scorer("boosting")
    assert np.abs(boost_scorer(val) - sc.boosting_proba(val)).max() < 1e-9


def test_one_row_equals_batch():
    val = get_split()["val"].head(10)
    sc = Scorer()
    batch = sc.boosting_proba(val)
    single = np.array([sc.score(val.iloc[i][INPUT_COLUMNS].to_dict())["probability_of_default"] for i in range(10)])
    assert np.abs(batch - single).max() < 1e-4  # the response rounds to 4 decimals
