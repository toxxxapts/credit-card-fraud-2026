from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from .config import ID_COLUMN, KNOWN_BOOLEAN_COLUMNS, KNOWN_CATEGORICAL_COLUMNS, TARGET


def _safe_divide(numerator: pd.Series, denominator: pd.Series, epsilon: float = 1e-6) -> pd.Series:
    denominator = pd.to_numeric(denominator, errors="coerce").abs().clip(lower=epsilon)
    return pd.to_numeric(numerator, errors="coerce") / denominator


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create leakage-safe row-level features.

    The function is defensive: it only creates a feature when all required source
    columns exist, so the project remains usable if Kaggle slightly changes a column.
    """
    df = frame.copy()

    if {"amount_usd", "account_balance_usd"}.issubset(df.columns):
        df["amount_to_balance"] = _safe_divide(df["amount_usd"], df["account_balance_usd"] + 1.0)
        df["log_amount_usd"] = np.log1p(pd.to_numeric(df["amount_usd"], errors="coerce").clip(lower=0))
        df["log_account_balance"] = np.log1p(
            pd.to_numeric(df["account_balance_usd"], errors="coerce").clip(lower=0)
        )

    if {"txn_count_last_24h", "hours_since_last_txn"}.issubset(df.columns):
        df["transactions_per_elapsed_hour"] = _safe_divide(
            df["txn_count_last_24h"], df["hours_since_last_txn"] + 1.0
        )
        df["rapid_repeat_transaction"] = (
            pd.to_numeric(df["hours_since_last_txn"], errors="coerce") < 1.0
        ).astype("int8")

    if {"merchant_risk_score", "amount_usd"}.issubset(df.columns):
        amount = np.log1p(pd.to_numeric(df["amount_usd"], errors="coerce").clip(lower=0))
        df["merchant_risk_x_log_amount"] = pd.to_numeric(
            df["merchant_risk_score"], errors="coerce"
        ) * amount

    if {"distance_from_home_km", "velocity_score"}.issubset(df.columns):
        df["distance_x_velocity"] = pd.to_numeric(
            df["distance_from_home_km"], errors="coerce"
        ) * pd.to_numeric(df["velocity_score"], errors="coerce")

    signal_columns = [column for column in KNOWN_BOOLEAN_COLUMNS if column in df.columns]
    if signal_columns:
        normalized = pd.DataFrame(index=df.index)
        for column in signal_columns:
            normalized[column] = _to_binary(df[column])
        df["fraud_signal_count"] = normalized.sum(axis=1).astype("int8")

    if "time_of_day_hour" in df.columns:
        hour = pd.to_numeric(df["time_of_day_hour"], errors="coerce")
        df["is_night_transaction"] = ((hour <= 5) | (hour >= 23)).astype("int8")
        radians = 2 * np.pi * hour.fillna(0) / 24.0
        df["hour_sin"] = np.sin(radians)
        df["hour_cos"] = np.cos(radians)

    if "day_of_week" in df.columns:
        day = pd.to_numeric(df["day_of_week"], errors="coerce")
        radians = 2 * np.pi * day.fillna(0) / 7.0
        df["day_sin"] = np.sin(radians)
        df["day_cos"] = np.cos(radians)

    if "distance_from_home_km" in df.columns:
        df["high_distance_flag"] = (
            pd.to_numeric(df["distance_from_home_km"], errors="coerce") > 40
        ).astype("int8")

    if "cvv_retry_count" in df.columns:
        df["multiple_cvv_retries"] = (
            pd.to_numeric(df["cvv_retry_count"], errors="coerce") >= 2
        ).astype("int8")

    if {"customer_age", "card_age_months"}.issubset(df.columns):
        customer_age_months = pd.to_numeric(df["customer_age"], errors="coerce") * 12
        df["card_age_to_customer_age"] = _safe_divide(
            df["card_age_months"], customer_age_months + 1.0
        )

    return df


def _to_binary(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype("int8")
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").fillna(0).clip(0, 1).astype("int8")

    normalized = series.astype("string").str.strip().str.lower()
    mapping = {
        "true": 1,
        "false": 0,
        "yes": 1,
        "no": 0,
        "1": 1,
        "0": 0,
    }
    return normalized.map(mapping).fillna(0).astype("int8")


def prepare_model_frames(
    train: pd.DataFrame,
    test: pd.DataFrame,
    use_engineered_features: bool = True,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    train_fe = engineer_features(train) if use_engineered_features else train.copy()
    test_fe = engineer_features(test) if use_engineered_features else test.copy()

    y = pd.to_numeric(train_fe[TARGET], errors="raise").astype("int8")
    test_ids = test_fe[ID_COLUMN].copy()

    drop_columns = [TARGET, ID_COLUMN]
    X = train_fe.drop(columns=[column for column in drop_columns if column in train_fe.columns])
    X_test = test_fe.drop(columns=[column for column in drop_columns if column in test_fe.columns])

    if set(X.columns) != set(X_test.columns):
        raise ValueError("Train and test feature names must match exactly.")
    X_test = X_test.loc[:, X.columns]

    return X, y, X_test, test_ids


def detect_categorical_columns(frame: pd.DataFrame) -> list[str]:
    detected = set(frame.select_dtypes(include=["object", "string", "category"]).columns)
    detected.update(column for column in KNOWN_CATEGORICAL_COLUMNS if column in frame.columns)
    return sorted(detected)


def clean_for_catboost(
    train: pd.DataFrame,
    test: pd.DataFrame,
    categorical_columns: Iterable[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert rows without learning statistics; keep numeric NaNs for CatBoost."""
    train_clean = train.copy()
    test_clean = test.copy()
    categorical_set = set(categorical_columns)

    for column in train_clean.columns:
        if column in categorical_set:
            train_clean[column] = train_clean[column].astype("string").fillna("__MISSING__").astype(str)
            test_clean[column] = test_clean[column].astype("string").fillna("__MISSING__").astype(str)
        else:
            train_clean[column] = pd.to_numeric(train_clean[column], errors="coerce")
            test_clean[column] = pd.to_numeric(test_clean[column], errors="coerce")
            train_clean[column] = train_clean[column].replace([np.inf, -np.inf], np.nan)
            test_clean[column] = test_clean[column].replace([np.inf, -np.inf], np.nan)

    return train_clean, test_clean
