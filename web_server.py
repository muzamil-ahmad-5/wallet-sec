"""FastAPI backend serving the Cyberpunk 3D Hacker Web Interface for DS-505."""

from __future__ import annotations

import io
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Dict, List
import joblib
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
WEB_DIR = PROJECT_ROOT / "web"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_generator import generate_mobile_wallet_dataset  # noqa: E402
from predict import predict_transactions  # noqa: E402
from preprocessing import build_preprocessor, stratified_split  # noqa: E402
from rules_and_decisions import get_rules_table  # noqa: E402
from ui_template import INDEX_HTML  # noqa: E402


DATA_PATH = PROJECT_ROOT / "dataset" / "mobile_wallet_transactions.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "random_forest.joblib"
NIGHT_HOURS = {22, 23, 0, 1, 2, 3, 4, 5}

app = FastAPI(title="DS-505 Cyber Fraud Defense API")
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


class SingleTransactionRequest(BaseModel):
    """Input payload for live single-transaction fraud scanning."""

    amount: float = Field(18500.0, gt=0)
    balance: float = Field(60000.0, gt=0)
    avg_7d: float = Field(3200.0, gt=0)
    txn_type: str = "P2P_Transfer"
    merchant_category: str = "Peer_Transfer"
    device_type: str = "Web_Wallet"
    location: str = "Karachi"
    auth_method: str = "OTP"
    hour: int = Field(2, ge=0, le=23)
    is_weekend: bool = False
    txns_last_10min: int = Field(1, ge=1)
    txns_last_24h: int = Field(3, ge=1)
    failed_logins_24h: int = Field(1, ge=0)
    is_new_device: bool = True
    ip_risk_flag: bool = False
    review_threshold: float = Field(0.20, ge=0.05, le=0.90)
    block_threshold: float = Field(0.75, ge=0.10, le=0.99)


_CACHED_DF: pd.DataFrame | None = None
_CACHED_MODEL_PATH: Path | None = None


def _load_df() -> pd.DataFrame:
    """Load dataset from disk, or generate deterministically in serverless mode."""
    global _CACHED_DF
    if _CACHED_DF is None:
        if DATA_PATH.exists():
            _CACHED_DF = pd.read_csv(DATA_PATH)
        else:
            _CACHED_DF = generate_mobile_wallet_dataset(
                n_transactions=30000, n_accounts=500, fraud_rate=0.02, seed=42
            )
    return _CACHED_DF


def _get_model_path() -> Path:
    """Return a loadable joblib model path, training to /tmp if missing/incompatible."""
    global _CACHED_MODEL_PATH
    if _CACHED_MODEL_PATH is not None and _CACHED_MODEL_PATH.exists():
        return _CACHED_MODEL_PATH

    if MODEL_PATH.exists():
        try:
            joblib.load(MODEL_PATH)
            _CACHED_MODEL_PATH = MODEL_PATH
            return _CACHED_MODEL_PATH
        except Exception:
            pass

    tmp_model = Path(tempfile.gettempdir()) / "random_forest.joblib"
    if not tmp_model.exists():
        df = _load_df()
        X_train, _, y_train, _ = stratified_split(df, test_size=0.20, random_state=42)
        pipe = Pipeline([
            ("prep", build_preprocessor()),
            ("model", RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            )),
        ])
        pipe.fit(X_train, y_train)
        joblib.dump(pipe, tmp_model)

    _CACHED_MODEL_PATH = tmp_model
    return _CACHED_MODEL_PATH


def build_single_row(req: SingleTransactionRequest) -> pd.DataFrame:
    """Convert API payload into the exact feature schema expected by src/predict.py."""
    day = 1 if req.is_weekend else 3
    ts = datetime(2025, 2, day, req.hour, 30, 0).strftime("%Y-%m-%d %H:%M:%S")
    ratio = round(req.amount / max(req.avg_7d, 1.0), 3)
    return pd.DataFrame([{
        "transaction_id": "TXN_CYBER_LIVE",
        "account_id": "WALLET_TARGET",
        "timestamp": ts,
        "transaction_amount": float(req.amount),
        "account_balance": float(req.balance),
        "transaction_type": req.txn_type,
        "device_type": req.device_type,
        "location": req.location,
        "merchant_category": req.merchant_category,
        "authentication_method": req.auth_method,
        "is_new_device": bool(req.is_new_device),
        "ip_risk_flag": bool(req.ip_risk_flag),
        "is_night": req.hour in NIGHT_HOURS,
        "is_weekend": bool(req.is_weekend),
        "transaction_hour": int(req.hour),
        "txns_last_10min": int(req.txns_last_10min),
        "txns_last_24h": int(req.txns_last_24h),
        "avg_amount_7d": float(req.avg_7d),
        "amount_to_avg_ratio": ratio,
        "failed_logins_24h": int(req.failed_logins_24h),
    }])


@app.get("/")
def serve_index() -> HTMLResponse:
    """Serve the Cyberpunk 3D Hacker web interface."""
    index_path = WEB_DIR / "index.html"
    if index_path.exists():
        return HTMLResponse(index_path.read_text(encoding="utf-8"))
    return HTMLResponse(INDEX_HTML)


@app.get("/api/health")
def health() -> Dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/api/diag")
def diagnostics() -> Dict[str, Any]:
    """Return runtime path diagnostics for cloud deployment troubleshooting."""
    return {
        "python": sys.version,
        "web_exists": (WEB_DIR / "index.html").exists(),
        "data_exists": DATA_PATH.exists(),
        "model_exists": MODEL_PATH.exists(),
    }


@app.get("/api/overview")
def get_overview() -> Dict[str, Any]:
    """Return real dataset KPIs, telemetry distributions, 3D sample points, and rules."""
    df = _load_df()
    total = int(len(df))
    fraud = int(df["is_fraud"].sum())
    legit = total - fraud

    hourly = [
        {
            "hour": int(h),
            "count": int(grp["is_fraud"].count()),
            "fraud_rate": round(float(grp["is_fraud"].mean() * 100), 2),
        }
        for h, grp in df.groupby("transaction_hour")
    ]

    def _group_rates(col: str) -> List[Dict[str, Any]]:
        return [
            {
                "label": str(k),
                "count": int(grp["is_fraud"].count()),
                "fraud_rate": round(float(grp["is_fraud"].mean() * 100), 2),
            }
            for k, grp in df.groupby(col)
        ]

    fraud_sample = df[df["is_fraud"] == 1].sample(n=min(220, fraud), random_state=42)
    legit_sample = df[df["is_fraud"] == 0].sample(n=380, random_state=42)
    points_df = pd.concat([legit_sample, fraud_sample], ignore_index=True)

    points_3d = [
        {
            "id": str(r["transaction_id"]),
            "velocity": int(r["txns_last_10min"]),
            "ratio": float(r["amount_to_avg_ratio"]),
            "amount": float(r["transaction_amount"]),
            "is_fraud": int(r["is_fraud"]),
            "location": str(r["location"]),
        }
        for _, r in points_df.iterrows()
    ]

    threat_feed_rows = df[df["is_fraud"] == 1].tail(12)
    threat_feed = [
        {
            "id": str(r["transaction_id"]),
            "account": str(r["account_id"]),
            "type": str(r["transaction_type"]),
            "amount": float(r["transaction_amount"]),
            "location": str(r["location"]),
            "velocity": int(r["txns_last_10min"]),
            "new_device": bool(r["is_new_device"]),
        }
        for _, r in threat_feed_rows.iterrows()
    ]

    return {
        "kpis": {
            "total_transactions": total,
            "fraud_transactions": fraud,
            "legitimate_transactions": legit,
            "fraud_percentage": round(fraud / total * 100, 2),
        },
        "hourly": hourly,
        "by_type": _group_rates("transaction_type"),
        "by_device": _group_rates("device_type"),
        "by_auth": _group_rates("authentication_method"),
        "rules": get_rules_table().to_dict(orient="records"),
        "points_3d": points_3d,
        "threat_feed": threat_feed,
    }


@app.post("/api/predict-single")
def predict_single(req: SingleTransactionRequest) -> Dict[str, Any]:
    """Score a single mobile wallet transaction via Random Forest + 6 rules."""
    row_df = build_single_row(req)
    scored = predict_transactions(
        row_df,
        model_path=_get_model_path(),
        review_threshold=req.review_threshold,
        block_threshold=req.block_threshold,
    ).iloc[0]

    return {
        "transaction_id": str(scored["transaction_id"]),
        "fraud_probability": float(scored["fraud_probability"]),
        "decision": str(scored["decision"]),
        "triggered_rules": str(scored["triggered_rules"]),
        "explanation": str(scored["explanation"]),
        "amount_to_avg_ratio": float(row_df.iloc[0]["amount_to_avg_ratio"]),
    }


@app.post("/api/predict-csv")
def predict_csv(
    file: UploadFile = File(...),
    review_threshold: Annotated[float, Form()] = 0.20,
    block_threshold: Annotated[float, Form()] = 0.75,
) -> JSONResponse:
    """Score an uploaded CSV file and return summary, flagged rows, and full CSV text."""
    raw_bytes = file.file.read()
    try:
        batch_df = pd.read_csv(io.BytesIO(raw_bytes))
        scored = predict_transactions(
            batch_df,
            model_path=_get_model_path(),
            review_threshold=review_threshold,
            block_threshold=block_threshold,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    counts = scored["decision"].value_counts().to_dict()
    flagged = (
        scored[scored["decision"] != "APPROVE"]
        .sort_values("fraud_probability", ascending=False)
        .head(100)
        .to_dict(orient="records")
    )

    total = int(len(scored))
    flagged_total = int((scored["decision"] != "APPROVE").sum())
    return JSONResponse({
        "summary": {
            "total": total,
            "approve": int(counts.get("APPROVE", 0)),
            "review": int(counts.get("REVIEW", 0)),
            "block": int(counts.get("BLOCK", 0)),
            "flagged_total": flagged_total,
            "flagged_pct": round(flagged_total / max(total, 1) * 100, 2),
        },
        "flagged_rows": flagged,
        "csv_output": scored.to_csv(index=False),
    })
