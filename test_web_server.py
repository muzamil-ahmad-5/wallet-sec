"""API and UI tests for the Cyberpunk 3D Hacker web interface (web_server.py)."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from starlette.datastructures import UploadFile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from web_server import (  # noqa: E402
    SingleTransactionRequest,
    get_overview,
    health,
    predict_csv,
    predict_single,
    serve_index,
)


def test_web_index_and_health() -> None:
    """Root route should serve the Cyberpunk 3D HTML interface."""
    assert health() == {"status": "ok"}
    resp = serve_index()
    html_text = resp.body.decode("utf-8")
    assert "WALLET-SEC" in html_text
    assert 'id="cyber3d"' in html_text

    from ui_template import INDEX_HTML  # noqa: E402
    assert "WALLET-SEC" in INDEX_HTML and 'id="cyber3d"' in INDEX_HTML


def test_overview_returns_real_dataset_metrics() -> None:
    """Overview endpoint must return real dataset KPIs, 3D cloud points, and 6 rules."""
    data = get_overview()
    assert data["kpis"]["total_transactions"] == 30000
    assert data["kpis"]["fraud_transactions"] == 600
    assert data["kpis"]["fraud_percentage"] == 2.0
    assert len(data["rules"]) == 6
    assert len(data["points_3d"]) > 100


def test_predict_single_endpoint() -> None:
    """Single transaction scanner must distinguish clean vs. velocity-burst attack."""
    clean_out = predict_single(SingleTransactionRequest(
        amount=1400, balance=65000, avg_7d=1500,
        txn_type="Merchant_Payment", device_type="Android",
        auth_method="Biometric", hour=14, txns_last_10min=1,
        txns_last_24h=2, failed_logins_24h=0,
        is_new_device=False, ip_risk_flag=False,
    ))
    assert clean_out["decision"] == "APPROVE"

    attack_out = predict_single(SingleTransactionRequest(
        amount=15000, balance=70000, avg_7d=3000,
        txn_type="P2P_Transfer", device_type="Web_Wallet",
        auth_method="OTP", hour=2, txns_last_10min=6,
        txns_last_24h=8, failed_logins_24h=3,
        is_new_device=True, ip_risk_flag=True,
    ))
    assert attack_out["decision"] == "BLOCK"
    assert "R1_VELOCITY_BURST" in attack_out["triggered_rules"]


def test_predict_csv_endpoint() -> None:
    """Batch CSV endpoint must score sample_transactions.csv cleanly."""
    sample_bytes = (PROJECT_ROOT / "dataset" / "sample_transactions.csv").read_bytes()
    upload = UploadFile(file=io.BytesIO(sample_bytes), filename="sample.csv")
    resp = predict_csv(file=upload)
    data = json.loads(resp.body.decode("utf-8"))
    assert data["summary"]["total"] == 200
    assert "APPROVE" in data["csv_output"]
