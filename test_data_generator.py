"""Unit tests for the DS-505 synthetic mobile wallet data generator."""

from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data_generator import generate_mobile_wallet_dataset  # noqa: E402


def test_ds505_core_schema_and_balance() -> None:
    """Dataset must satisfy row, account, feature-type, and 1%-3% fraud rules."""
    df = generate_mobile_wallet_dataset(n_transactions=30000, n_accounts=500, fraud_rate=0.02, seed=42)

    assert len(df) >= 20000
    assert df["account_id"].nunique() >= 100
    feature_cols = [c for c in df.columns if c not in {"transaction_id", "account_id", "is_fraud"}]
    assert len(feature_cols) >= 10

    fraud_rate = df["is_fraud"].mean()
    assert 0.01 <= fraud_rate <= 0.03

    assert df.isna().sum().sum() == 0
    assert df["transaction_id"].nunique() == len(df)


def test_seeded_reproducibility() -> None:
    """Two runs with the same seed must produce identical records."""
    df1 = generate_mobile_wallet_dataset(n_transactions=20000, n_accounts=150, fraud_rate=0.02, seed=123)
    df2 = generate_mobile_wallet_dataset(n_transactions=20000, n_accounts=150, fraud_rate=0.02, seed=123)
    pd.testing.assert_frame_equal(df1, df2)


def test_compulsory_mobile_wallet_patterns_and_non_triviality() -> None:
    """Verify all three compulsory fraud patterns and non-trivial class overlap."""
    df = generate_mobile_wallet_dataset(n_transactions=30000, n_accounts=500, fraud_rate=0.02, seed=42)
    fraud = df[df["is_fraud"] == 1]
    legit = df[df["is_fraud"] == 0]

    # 1. Velocity burst (>= 5 transfers within 10 minutes)
    assert (fraud["txns_last_10min"] >= 5).sum() >= 50
    assert 5 <= (legit["txns_last_10min"] >= 4).sum() <= 200  # small set of legitimate look-alikes

    # 2. New-device login flag present in both fraud and legitimate traffic
    assert fraud["is_new_device"].sum() >= 50
    assert legit["is_new_device"].sum() >= 100

    # 3. Large night-time transfers present in both fraud and legitimate traffic
    fraud_large_night = fraud["is_night"] & (fraud["amount_to_avg_ratio"] >= 3.0)
    legit_large_night = legit["is_night"] & (legit["amount_to_avg_ratio"] >= 2.5)
    assert fraud_large_night.sum() >= 50
    assert legit_large_night.sum() >= 50


def test_timestamp_consistency() -> None:
    """Derived hour, night, and weekend flags must match the timestamp."""
    df = generate_mobile_wallet_dataset(n_transactions=20000, n_accounts=150, fraud_rate=0.02, seed=7)
    ts = pd.to_datetime(df["timestamp"])

    assert (df["transaction_hour"] == ts.dt.hour).all()
    assert (df["is_weekend"] == (ts.dt.dayofweek >= 5)).all()
    assert (df["is_night"] == ts.dt.hour.isin([22, 23, 0, 1, 2, 3, 4, 5])).all()
