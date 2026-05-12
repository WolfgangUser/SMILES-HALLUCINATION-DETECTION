"""
splitting.py — Train / validation / test split utilities.

Strategy: Stratified 5-fold cross-validation.
Each fold uses 4/5 for train+val and 1/5 for test.
Within train+val, 15% is reserved for validation (threshold tuning).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


def split_data(
    y: np.ndarray,
    df: pd.DataFrame | None = None,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray | None, np.ndarray]]:
    """Stratified 5-fold split.

    Returns a list of (idx_train, idx_val, idx_test) tuples.
    All indices are non-overlapping; together they cover every sample.
    """
    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    idx = np.arange(len(y))

    splits = []
    for _, idx_test in skf.split(idx, y):
        idx_trainval = np.setdiff1d(idx, idx_test)

        # Carve out a validation subset for threshold/weight tuning
        idx_train, idx_val = train_test_split(
            idx_trainval,
            test_size=val_size,
            random_state=random_state,
            stratify=y[idx_trainval],
        )
        splits.append((idx_train, idx_val, idx_test))

    return splits