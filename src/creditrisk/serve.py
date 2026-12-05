"""Inference: raw application inputs in, score, band and reasons out. Needs no raw data and no PyTorch (ONNX runtime)."""
import json
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd

from .calibration import apply_platt
from .data import BILL, PAY, PAYAMT
from .explain import reasons

MODELS = Path(__file__).resolve().parents[2] / "models"
RESULTS = Path(__file__).resolve().parents[2] / "results"

INPUT_COLUMNS = ["LIMIT_BAL", "AGE", "EDUCATION", *PAY, *BILL, *PAYAMT]


class Scorer:
    def __init__(self):
        self.fb = joblib.load(MODELS / "features.joblib")
        self.boost = joblib.load(MODELS / "boosting.joblib")
        self.cal_boost = joblib.load(MODELS / "calibrator_boosting.joblib")
        self.cal_mlp = joblib.load(MODELS / "calibrator_mlp.joblib")
        self.session = ort.InferenceSession(str(MODELS / "mlp.onnx"), providers=["CPUExecutionProvider"])
        self.typical = json.loads((MODELS / "typical.json").read_text())
        d = json.loads((RESULTS / "decisions.json").read_text())["families"]["boosting"]
        self.threshold, self.refer_low, self.refer_high = d["threshold"], d["refer_low"], d["refer_high"]

    def _frame(self, rows: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(rows)[INPUT_COLUMNS]
        df["SEX"], df["MARRIAGE"] = 1, 1  # not used by any model; present only because the frame schema carries them
        return df

    def boosting_proba(self, df: pd.DataFrame) -> np.ndarray:
        return apply_platt(self.cal_boost, self.boost.predict_proba(self.fb.tabular(df))[:, 1])

    def mlp_proba(self, df: pd.DataFrame) -> np.ndarray:
        codes, nums = self.fb.nn(df)
        raw = self.session.run(["p"], {"codes": codes, "nums": nums})[0].reshape(-1)
        return apply_platt(self.cal_mlp, raw)

    def band(self, p: float) -> str:
        return "lower risk" if p < self.refer_low else "refer to a person" if p < self.refer_high else "higher risk"

    def score(self, row: dict) -> dict:
        df = self._frame([row])
        p = float(self.boosting_proba(df)[0])
        return {
            "probability_of_default": round(p, 4),
            "band": self.band(p),
            "reasons": [{"factor": r["factor"], "risk_points": round(r["risk_points"], 1)} for r in reasons(self.boosting_proba, df, self.typical)],
            "pytorch_probability": round(float(self.mlp_proba(df)[0]), 4),
            "thresholds": {"refer_from": round(self.refer_low, 4), "higher_risk_from": round(self.refer_high, 4)},
        }
