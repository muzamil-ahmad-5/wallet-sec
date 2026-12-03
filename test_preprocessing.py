"""Unit tests for preprocessing pipelines, leak-free splits, and saved models."""

from __future__ import annotations

import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from preprocessing import (  # noqa: E402
    build_preprocessor,
    chronological_split,
    stratified_split,
)


def _load_sample() -> pd.DataFrame:
    return pd.read_csv(PROJECT_ROOT / "dataset" / "mobile_wallet_transactions.csv")


def test_stratified_split_and_no_leakage() -> None:
    """Verify 80/20 split proportions, zero NaNs, and train-only scaler fitting."""
    df = _load_sample()
    X_train, X_test, y_train, y_test = stratified_split(df, test_size=0.20, random_state=42)

    assert len(X_train) == 24000
    assert len(X_test) == 6000
    assert abs(y_train.mean() - y_test.mean()) < 1e-3

    prep = build_preprocessor()
    X_train_t = prep.fit_transform(X_train)
    X_test_t = prep.transform(X_test)

    assert not np.isnan(X_train_t).any()
    assert not np.isnan(X_test_t).any()
    # StandardScaler fitted only on train: numeric train columns should have ~0 mean
    assert np.allclose(X_train_t[:, :14].mean(axis=0), 0.0, atol=1e-9)

    feature_names = prep.named_steps["columns"].get_feature_names_out()
    assert all("transaction_id" not in name and "account_id" not in name for name in feature_names)


def test_chronological_split_ordering() -> None:
    """Verify earliest 80% precede latest 20% with zero temporal overlap."""
    df = _load_sample()
    X_train, X_test, _, _ = chronological_split(df, test_size=0.20)
    assert pd.to_datetime(X_train["timestamp"]).max() <= pd.to_datetime(X_test["timestamp"]).min()


def test_saved_joblib_models_predict() -> None:
    """Verify all saved joblib pipelines load cleanly and score transactions."""
    df = _load_sample().head(25).drop(columns=["is_fraud"])
    for model_file in [
        "logistic_regression.joblib",
        "decision_tree.joblib",
        "random_forest.joblib",
        "isolation_forest.joblib",
        "random_forest_chronological.joblib",
    ]:
        model_path = PROJECT_ROOT / "models" / model_file
        assert model_path.exists(), f"Missing model artifact: {model_path}"
        pipe = joblib.load(model_path)
        preds = pipe.predict(df)
        assert len(preds) == len(df)
