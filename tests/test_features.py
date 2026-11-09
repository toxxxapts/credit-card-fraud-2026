import numpy as np
import pandas as pd

from src.features import engineer_features, prepare_model_frames


def sample_frame(include_target: bool = True) -> pd.DataFrame:
    data = {
        "id": [1, 2],
        "amount_usd": [100.0, 50.0],
        "account_balance_usd": [900.0, 0.0],
        "txn_count_last_24h": [2, 8],
        "hours_since_last_txn": [12.0, 0.25],
        "merchant_risk_score": [10.0, 85.0],
        "distance_from_home_km": [5.0, 80.0],
        "velocity_score": [0.2, 0.9],
        "time_of_day_hour": [13, 2],
        "day_of_week": [1, 6],
        "cvv_retry_count": [0, 2],
        "customer_age": [35, 21],
        "card_age_months": [60, 3],
        "used_vpn": [False, True],
        "ip_country_mismatch": [0, 1],
        "is_foreign_transaction": [False, True],
        "is_new_merchant": [False, True],
        "billing_shipping_mismatch": [False, True],
        "is_ai_generated_scam_attempt": [False, False],
        "merchant_category": ["Grocery", "Crypto Exchange"],
    }
    if include_target:
        data["is_fraud"] = [0, 1]
    return pd.DataFrame(data)


def test_engineering_creates_expected_features() -> None:
    result = engineer_features(sample_frame())
    expected = {
        "amount_to_balance",
        "transactions_per_elapsed_hour",
        "merchant_risk_x_log_amount",
        "distance_x_velocity",
        "fraud_signal_count",
        "is_night_transaction",
        "multiple_cvv_retries",
    }
    assert expected.issubset(result.columns)
    assert np.isfinite(result["amount_to_balance"]).all()
    assert result.loc[1, "fraud_signal_count"] == 5
    assert result.loc[1, "is_night_transaction"] == 1


def test_prepare_model_frames_removes_id_and_target() -> None:
    train = sample_frame(include_target=True)
    test = sample_frame(include_target=False)
    X, y, X_test, test_ids = prepare_model_frames(train, test)

    assert "id" not in X.columns
    assert "is_fraud" not in X.columns
    assert list(X.columns) == list(X_test.columns)
    assert y.tolist() == [0, 1]
    assert test_ids.tolist() == [1, 2]
