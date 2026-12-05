"""Load a trained family and return a function: DataFrame of raw inputs -> calibrated probability of default."""
import joblib
import numpy as np
import torch

from . import models as M
from .data import ROOT
from .calibration import apply_platt

MODELS = ROOT / "models"


def load_scorer(family: str, seed: int | None = None):
    fb = joblib.load(MODELS / "features.joblib")
    cal = joblib.load(MODELS / f"calibrator_{family}.joblib")
    if family in ("logistic", "boosting"):
        m = joblib.load(MODELS / f"{family}.joblib")
        raw = lambda df: m.predict_proba(fb.tabular(df))[:, 1]
    else:
        ck = torch.load(MODELS / f"mlp_seed{seed}.pt")
        net = M.Net(ck["cards"], ck["n_num"], ck["params"])
        net.load_state_dict(ck["state"])
        raw = lambda df: M.predict_net(net, *fb.nn(df))
    return raw, (lambda df: apply_platt(cal, raw(df)))
