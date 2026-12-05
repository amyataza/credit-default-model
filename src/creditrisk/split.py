"""The frozen train / validation / test split.

Stratified 60/20/20 with a fixed seed, decided before any model was fitted. The data has no dates, so this is a random
split, not a time-based one; the README says so. Test labels are only returned when `include_test_labels=True`, and
only scripts/final_test.py may ask for that (tests/test_guards.py enforces it).
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from .data import TARGET, clean, load_raw

SEED = 20240601
FRACTIONS = (0.6, 0.2, 0.2)


def get_split(include_test_labels: bool = False) -> dict[str, pd.DataFrame]:
    df, _ = clean(load_raw())
    train_val, test = train_test_split(df, test_size=FRACTIONS[2], stratify=df[TARGET], random_state=SEED)
    train, val = train_test_split(
        train_val, test_size=FRACTIONS[1] / (FRACTIONS[0] + FRACTIONS[1]), stratify=train_val[TARGET], random_state=SEED
    )
    if not include_test_labels:
        test = test.drop(columns=[TARGET])
    return {"train": train.reset_index(drop=True), "val": val.reset_index(drop=True), "test": test.reset_index(drop=True)}
