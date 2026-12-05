"""One feature builder, fitted on the training rows only and reused unchanged at inference.

SEX and MARRIAGE are deliberately not features (they are kept in the data for the fairness audit). Every input is
something known before the outcome month: April-September 2005 bills, payments and repayment status.

Two views of the same features:
- `tabular(df)`: a numeric matrix (scaled numbers plus one-hot categories) for logistic regression and boosting.
- `nn(df)`: integer category codes (for embeddings) and the scaled numbers, for the PyTorch model.
"""
import numpy as np
import pandas as pd

from .data import BILL, PAY, PAYAMT

PAY_LEVELS = list(range(-2, 9))  # -2..8, the range present in the data
EDU_LEVELS = [1, 2, 3, 4]


def _signed_log(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Unscaled numeric features derived from one row each. No statistics are learned here."""
    out = pd.DataFrame(index=df.index)
    out["log_limit"] = np.log(df["LIMIT_BAL"])
    out["age"] = df["AGE"]
    for b, p in zip(BILL, PAYAMT):
        out[f"slog_{b}"] = _signed_log(df[b].to_numpy(float))
        out[f"slog_{p}"] = _signed_log(df[p].to_numpy(float))
    for i, b in enumerate(BILL, 1):  # how much of the limit is in use
        out[f"util_{i}"] = (df[b] / df["LIMIT_BAL"]).clip(-1, 2)
    for i in range(1, 6):  # payment made in month i against the previous month's statement (BILL_AMT{i+1})
        prev = df[f"BILL_AMT{i + 1}"].to_numpy(float)
        ratio = np.where(prev > 0, df[f"PAY_AMT{i}"].to_numpy(float) / np.where(prev > 0, prev, 1.0), 1.0)
        out[f"pay_ratio_{i}"] = np.clip(ratio, 0, 5)
    pay = df[PAY].to_numpy()
    out["n_late"] = (pay > 0).sum(axis=1)
    out["max_delay"] = pay.max(axis=1)
    out["n_revolving"] = (pay == 0).sum(axis=1)
    return out


class FeatureBuilder:
    def fit(self, train: pd.DataFrame) -> "FeatureBuilder":
        num = numeric_frame(train)
        self.columns = list(num.columns)
        self.mean = num.mean().to_numpy()
        self.std = num.std(ddof=0).replace(0, 1.0).to_numpy()
        return self

    def numbers(self, df: pd.DataFrame) -> np.ndarray:
        return ((numeric_frame(df)[self.columns].to_numpy() - self.mean) / self.std).astype(np.float32)

    def cat_codes(self, df: pd.DataFrame) -> np.ndarray:
        """Integer codes: six PAY columns (levels -2..8 -> 0..10) then EDUCATION (1..4 -> 0..3). Unseen levels are clipped."""
        pay = np.clip(df[PAY].to_numpy(), PAY_LEVELS[0], PAY_LEVELS[-1]) - PAY_LEVELS[0]
        edu = np.clip(df["EDUCATION"].to_numpy(), 1, 4) - 1
        return np.column_stack([pay, edu]).astype(np.int64)

    cat_cardinalities = [len(PAY_LEVELS)] * len(PAY) + [len(EDU_LEVELS)]

    def tabular(self, df: pd.DataFrame) -> np.ndarray:
        codes = self.cat_codes(df)
        onehots = [np.eye(card, dtype=np.float32)[codes[:, j]] for j, card in enumerate(self.cat_cardinalities)]
        return np.hstack([self.numbers(df), *onehots])

    def nn(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return self.cat_codes(df), self.numbers(df)

    def tabular_names(self) -> list[str]:
        names = list(self.columns)
        for j, card in enumerate(self.cat_cardinalities):
            col = PAY[j] if j < len(PAY) else "EDUCATION"
            levels = PAY_LEVELS if j < len(PAY) else EDU_LEVELS
            names += [f"{col}={lv}" for lv in levels]
        return names
