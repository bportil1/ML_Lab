from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd

from ml_lab.data.scientific_inputs import read_model_table


def load_csv_dataset(
    paths: Sequence[str | Path],
    *,
    label_column: str | None = None,
) -> tuple[pd.DataFrame, pd.Series | None]:
    if not paths:
        raise ValueError("at least one CSV path is required")
    frames = [read_model_table(path, preserve_columns=[label_column] if label_column is not None else (), require_numeric_features=True) for path in paths]
    data = pd.concat(frames, ignore_index=True)
    y = None
    if label_column is not None:
        if label_column not in data.columns:
            raise ValueError(f"label column {label_column!r} was not found")
        y = data[label_column].copy()
        data = data.drop(columns=[label_column])
    if data.empty:
        raise ValueError("dataset contains no feature columns")
    if data.isna().any().any():
        raise ValueError("feature matrix contains missing values; imputation is not implicit")
    return data, y
