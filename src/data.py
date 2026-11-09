from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import ID_COLUMN, TARGET


DEFAULT_KAGGLE_DIR = Path("/kaggle/input/playground-series-s6e11")


def candidate_data_dirs(user_dir: str | Path | None = None) -> Iterable[Path]:
    if user_dir is not None:
        yield Path(user_dir)
    yield DEFAULT_KAGGLE_DIR
    yield Path("data/raw")
    yield Path(".")


def resolve_data_dir(user_dir: str | Path | None = None) -> Path:
    for directory in candidate_data_dirs(user_dir):
        train_path = directory / "train.csv"
        test_path = directory / "test.csv"
        if train_path.exists() and test_path.exists():
            return directory.resolve()

    checked = ", ".join(str(path) for path in candidate_data_dirs(user_dir))
    raise FileNotFoundError(
        "Could not find train.csv and test.csv. Checked: " + checked + ". "
        "Join the Kaggle competition, accept its rules, and download/attach the data first."
    )


def load_competition_data(user_dir: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    data_dir = resolve_data_dir(user_dir)
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")

    sample_path = data_dir / "sample_submission.csv"
    sample = pd.read_csv(sample_path) if sample_path.exists() else None

    validate_frames(train, test)
    return train, test, sample


def validate_frames(train: pd.DataFrame, test: pd.DataFrame) -> None:
    if TARGET not in train.columns:
        raise ValueError(f"Training data must contain target column {TARGET!r}.")
    if TARGET in test.columns:
        raise ValueError(f"Test data unexpectedly contains target column {TARGET!r}.")
    if ID_COLUMN not in train.columns or ID_COLUMN not in test.columns:
        raise ValueError(f"Both train and test must contain ID column {ID_COLUMN!r}.")

    train_features = set(train.columns) - {TARGET}
    test_features = set(test.columns)
    if train_features != test_features:
        missing_in_test = sorted(train_features - test_features)
        extra_in_test = sorted(test_features - train_features)
        raise ValueError(
            "Train/test feature mismatch. "
            f"Missing in test: {missing_in_test}; extra in test: {extra_in_test}."
        )
