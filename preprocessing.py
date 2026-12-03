"""Preprocessing, feature engineering, and leak-free splitting for DS-505."""

from __future__ import annotations

from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


TARGET_COL = "is_fraud"
DROP_ID_COLS = ["transaction_id", "account_id", "timestamp"]

NUMERIC_FEATURES = [
    "transaction_amount",
    "account_balance",
    "transaction_hour",
    "txns_last_10min",
    "txns_last_24h",
    "avg_amount_7d",
    "amount_to_avg_ratio",
    "failed_logins_24h",
    "day_of_week",
    "hour_sin",
    "hour_cos",
    "log_amount",
    "log_balance",
    "amount_to_balance_ratio",
]

BOOLEAN_FEATURES = [
    "is_new_device",
    "ip_risk_flag",
    "is_night",
    "is_weekend",
    "night_high_amount",
    "new_device_risk_ip",
]

CATEGORICAL_FEATURES = [
    "transaction_type",
    "device_type",
    "location",
    "merchant_category",
    "authentication_method",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create row-level temporal and ratio features without target or cross-split leakage."""
    out = df.copy()

    ts = pd.to_datetime(out["timestamp"])
    hour = ts.dt.hour.astype(float)
    out["day_of_week"] = ts.dt.dayofweek.astype(int)
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)

    amount = pd.to_numeric(out["transaction_amount"], errors="coerce").clip(lower=0.0)
    balance = pd.to_numeric(out["account_balance"], errors="coerce").clip(lower=0.0)
    out["log_amount"] = np.log1p(amount)
    out["log_balance"] = np.log1p(balance)
    out["amount_to_balance_ratio"] = amount / np.maximum(balance, 1.0)

    out["night_high_amount"] = (
        out["is_night"].astype(bool) & (out["amount_to_avg_ratio"] >= 3.0)
    ).astype(int)
    out["new_device_risk_ip"] = (
        out["is_new_device"].astype(bool) & out["ip_risk_flag"].astype(bool)
    ).astype(int)

    for col in BOOLEAN_FEATURES:
        out[col] = out[col].astype(int)

    return out[NUMERIC_FEATURES + BOOLEAN_FEATURES + CATEGORICAL_FEATURES]


def build_preprocessor() -> Pipeline:
    """Build a scikit-learn Pipeline combining feature engineering and ColumnTransformer."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    boolean_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("bool", boolean_pipeline, BOOLEAN_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return Pipeline([
        ("features", FunctionTransformer(engineer_features, validate=False)),
        ("columns", column_transformer),
    ])


def stratified_split(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split dataset into stratified 80/20 train and test sets without modifying raw data."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].astype(int)
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def chronological_split(
    df: pd.DataFrame,
    test_size: float = 0.20,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split dataset chronologically: earliest (1 - test_size) for train, latest test_size for test."""
    ordered = df.assign(_ts=pd.to_datetime(df["timestamp"])).sort_values("_ts").drop(columns=["_ts"])
    split_idx = int(len(ordered) * (1.0 - test_size))
    train_df = ordered.iloc[:split_idx]
    test_df = ordered.iloc[split_idx:]
    return (
        train_df.drop(columns=[TARGET_COL]),
        test_df.drop(columns=[TARGET_COL]),
        train_df[TARGET_COL].astype(int),
        test_df[TARGET_COL].astype(int),
    )
