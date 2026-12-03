"""Unit tests for the 6 business rules, hybrid decision engine, and src/predict.py."""

from __future__ import annotations

import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from predict import predict_transactions  # noqa: E402
from rules_and_decisions import (  # noqa: E402
    compute_hybrid_cost,
    decide_transaction,
    evaluate_row_rules,
    get_rules_table,
)


def _clean_row(**overrides) -> pd.Series:
    base = {
        "transaction_id": "TXN_TEST_01",
        "account_id": "WALLET_0001",
        "timestamp": "2025-02-10 14:30:00",
        "transaction_amount": 1500.0,
        "account_balance": 50000.0,
        "transaction_type": "Merchant_Payment",
        "device_type": "Android",
        "location": "Multan",
        "merchant_category": "Groceries",
        "authentication_method": "Biometric",
        "is_new_device": False,
        "ip_risk_flag": False,
        "is_night": False,
        "is_weekend": False,
        "transaction_hour": 14,
        "txns_last_10min": 1,
        "txns_last_24h": 2,
        "avg_amount_7d": 1500.0,
        "amount_to_avg_ratio": 1.0,
        "failed_logins_24h": 0,
    }
    base.update(overrides)
    return pd.Series(base)


def test_six_business_rules_trigger_accurately() -> None:
    """Verify all six business rules individually fire on matching inputs and stay off on clean rows."""
    assert len(get_rules_table()) == 6

    clean_ids, _ = evaluate_row_rules(_clean_row())
    assert clean_ids == []

    assert "R1_VELOCITY_BURST" in evaluate_row_rules(_clean_row(txns_last_10min=5))[0]
    assert "R2_NEW_DEVICE" in evaluate_row_rules(_clean_row(is_new_device=True))[0]
    assert "R3_LARGE_NIGHT_TXN" in evaluate_row_rules(_clean_row(is_night=True, amount_to_avg_ratio=3.2))[0]
    assert "R4_SUSPICIOUS_IP" in evaluate_row_rules(_clean_row(ip_risk_flag=True))[0]
    assert "R5_MULTIPLE_FAILED_LOGINS" in evaluate_row_rules(_clean_row(failed_logins_24h=3))[0]
    assert "R6_UNUSUALLY_LARGE_AMOUNT" in evaluate_row_rules(_clean_row(amount_to_avg_ratio=4.5))[0]


def test_decision_engine_outputs_approve_review_block() -> None:
    """Verify hybrid decision engine generates APPROVE, REVIEW, and BLOCK appropriately."""
    clean = _clean_row()
    d_approve, _, _ = decide_transaction(0.02, clean)
    d_review, _, _ = decide_transaction(0.30, clean)
    d_block_prob, _, _ = decide_transaction(0.85, clean)
    d_block_rules, _, _ = decide_transaction(
        0.30, _clean_row(is_new_device=True, ip_risk_flag=True)
    )

    assert d_approve == "APPROVE"
    assert d_review == "REVIEW"
    assert d_block_prob == "BLOCK"
    assert d_block_rules == "BLOCK"


def test_predict_matches_training_preprocessing_parity() -> None:
    """Verify src/predict.py uses identical pipeline preprocessing and output schema."""
    df = pd.read_csv(PROJECT_ROOT / "dataset" / "mobile_wallet_transactions.csv").head(50)
    model_path = PROJECT_ROOT / "models" / "random_forest.joblib"

    rf_pipe = joblib.load(model_path)
    expected_probs = rf_pipe.predict_proba(df.drop(columns=["is_fraud"]))[:, 1]
    scored = predict_transactions(df, model_path=model_path)

    assert list(scored.columns) == [
        "transaction_id",
        "account_id",
        "timestamp",
        "transaction_amount",
        "fraud_probability",
        "decision",
        "triggered_rules",
        "explanation",
    ]
    assert np.allclose(scored["fraud_probability"].to_numpy(), expected_probs, atol=1e-6)
    assert set(scored["decision"]).issubset({"APPROVE", "REVIEW", "BLOCK"})


def test_predict_rejects_missing_columns() -> None:
    """Missing required raw features must raise a clear ValueError."""
    bad_df = pd.DataFrame({"transaction_id": ["TXN_1"], "transaction_amount": [100.0]})
    with pytest.raises(ValueError, match="missing required columns"):
        predict_transactions(bad_df)


def test_cost_summary_accounting() -> None:
    """Verify hybrid cost accounting adds up across caught, missed, reviewed, and blocked."""
    y_true = np.array([0, 0, 1, 1])
    decisions = pd.Series(["APPROVE", "REVIEW", "REVIEW", "APPROVE"])
    summary = compute_hybrid_cost(y_true, decisions)
    assert summary["fraud_caught"] == 1
    assert summary["fraud_missed"] == 1
    assert summary["reviewed_count"] == 2
    assert summary["total_cost"] == 15000.0 + 2 * 350.0


def test_dashboard_single_transaction_scoring() -> None:
    """Verify the Streamlit app's single-transaction builder scores via predict_transactions."""
    sys.path.insert(0, str(PROJECT_ROOT))
    from app import build_single_transaction_df  # noqa: E402

    suspicious_row = build_single_transaction_df(
        amount=45000.0,
        balance=50000.0,
        txn_type="P2P_Transfer",
        device_type="Web_Wallet",
        location="Karachi",
        merchant_category="Peer_Transfer",
        auth_method="OTP",
        is_new_device=True,
        ip_risk_flag=True,
        hour=2,
        is_weekend=False,
        txns_last_10min=6,
        txns_last_24h=7,
        avg_amount_7d=3000.0,
        failed_logins_24h=3,
    )
    scored = predict_transactions(suspicious_row)
    assert len(scored) == 1
    assert scored.iloc[0]["decision"] in {"REVIEW", "BLOCK"}
    assert "R1_VELOCITY_BURST" in scored.iloc[0]["triggered_rules"]


def test_cyber_3d_visuals_render() -> None:
    """Verify the 3D animated HTML component and Plotly 3D/gauge figures build cleanly."""
    from cyber_visuals import (  # noqa: E402
        build_3d_risk_space_figure,
        build_cyber_3d_scene_html,
        build_risk_gauge,
    )

    html = build_cyber_3d_scene_html(decision="BLOCK", fraud_prob=0.92, total_txns=30000, fraud_count=600)
    assert "<canvas" in html and "THREAT INTERCEPTED" in html

    df = pd.read_csv(PROJECT_ROOT / "dataset" / "mobile_wallet_transactions.csv").head(200)
    fig_3d = build_3d_risk_space_figure(df, max_legit_sample=50)
    assert len(fig_3d.data) == 2

    gauge = build_risk_gauge(0.82, "BLOCK")
    assert len(gauge.data) == 1

