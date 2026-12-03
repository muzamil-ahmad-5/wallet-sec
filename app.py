"""Cyber-style 3D Streamlit dashboard for DS-505 Mobile Wallet Fraud Detection."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cyber_visuals import (  # noqa: E402
    CYBER_CSS,
    build_3d_risk_space_figure,
    build_cyber_3d_scene_html,
    build_risk_gauge,
)
from predict import REQUIRED_INPUT_COLUMNS, predict_transactions  # noqa: E402
from rules_and_decisions import get_rules_table  # noqa: E402


DATA_PATH = PROJECT_ROOT / "dataset" / "mobile_wallet_transactions.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "random_forest.joblib"
NIGHT_HOURS = {22, 23, 0, 1, 2, 3, 4, 5}


@st.cache_data
def load_dataset() -> pd.DataFrame:
    """Load the generated Mobile Wallet dataset."""
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_3d_risk_figure() -> object:
    """Cache the 3D Plotly risk scatter figure for smooth tab switching."""
    return build_3d_risk_space_figure(load_dataset())


def render_kpis(total_txns: int, fraud_txns: int, label_prefix: str = "") -> None:
    """Display the four core transaction KPIs."""
    legit_txns = total_txns - fraud_txns
    fraud_pct = (fraud_txns / total_txns * 100.0) if total_txns else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"{label_prefix}Total Transactions", f"{total_txns:,}")
    c2.metric(f"{label_prefix}Fraudulent Transactions", f"{fraud_txns:,}")
    c3.metric(f"{label_prefix}Legitimate Transactions", f"{legit_txns:,}")
    c4.metric(f"{label_prefix}Fraud Percentage", f"{fraud_pct:.2f}%")


def build_single_transaction_df(
    amount: float,
    balance: float,
    txn_type: str,
    device_type: str,
    location: str,
    merchant_category: str,
    auth_method: str,
    is_new_device: bool,
    ip_risk_flag: bool,
    hour: int,
    is_weekend: bool,
    txns_last_10min: int,
    txns_last_24h: int,
    avg_amount_7d: float,
    failed_logins_24h: int,
) -> pd.DataFrame:
    """Assemble a single-row DataFrame matching the training/prediction schema."""
    day = 1 if is_weekend else 3
    ts = datetime(2025, 2, day, hour, 30, 0).strftime("%Y-%m-%d %H:%M:%S")
    ratio = round(amount / max(avg_amount_7d, 1.0), 3)

    return pd.DataFrame([{
        "transaction_id": "TXN_LIVE_001",
        "account_id": "WALLET_LIVE",
        "timestamp": ts,
        "transaction_amount": float(amount),
        "account_balance": float(balance),
        "transaction_type": txn_type,
        "device_type": device_type,
        "location": location,
        "merchant_category": merchant_category,
        "authentication_method": auth_method,
        "is_new_device": bool(is_new_device),
        "ip_risk_flag": bool(ip_risk_flag),
        "is_night": hour in NIGHT_HOURS,
        "is_weekend": bool(is_weekend),
        "transaction_hour": int(hour),
        "txns_last_10min": int(txns_last_10min),
        "txns_last_24h": int(txns_last_24h),
        "avg_amount_7d": float(avg_amount_7d),
        "amount_to_avg_ratio": ratio,
        "failed_logins_24h": int(failed_logins_24h),
    }])


def _cyber_bar(series: pd.Series, title: str, color: str = "#00f5d4"):
    fig = px.bar(
        x=series.index,
        y=series.values,
        labels={"x": "", "y": "Fraud Rate (%)"},
        title=title,
        color_discrete_sequence=[color],
    )
    fig.update_layout(
        paper_bgcolor="rgba(6, 12, 28, 0.78)",
        plot_bgcolor="rgba(6, 12, 28, 0.78)",
        font=dict(color="#d9f8ff", family="JetBrains Mono, monospace"),
        height=310,
        margin=dict(l=20, r=20, t=42, b=20),
    )
    return fig


def main() -> None:
    """Render the DS-505 Cyber-Style 3D Mobile Wallet Fraud Detection dashboard."""
    st.set_page_config(page_title="DS-505 Cyber Fraud Shield", layout="wide")
    st.markdown(CYBER_CSS, unsafe_allow_html=True)

    df = load_dataset()
    total_txns = len(df)
    fraud_txns = int(df["is_fraud"].sum())

    if "live_decision" not in st.session_state:
        st.session_state["live_decision"] = "MONITOR"
        st.session_state["live_prob"] = fraud_txns / total_txns

    st.markdown(
        """
        <div class="cyber-banner">
          <span class="cyber-badge">DS-505 CYBER DEFENSE HUD // MOBILE WALLET</span>
          <h1 style="margin:0;font-size:1.85rem;">Mobile Wallet Fraud & Suspicious Transaction Shield</h1>
          <p style="margin:6px 0 0;color:#93c5fd;font-family:'JetBrains Mono',monospace;font-size:0.86rem;">
            Real-Time 3D Threat Telemetry | Random Forest + 6 Domain Rules (APPROVE / REVIEW / BLOCK)
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_kpis(total_txns, fraud_txns)

    st.sidebar.header("Cyber Engine Controls")
    review_thr = st.sidebar.slider("REVIEW Threshold", 0.05, 0.60, 0.20, 0.05)
    block_thr = st.sidebar.slider("BLOCK Threshold", 0.50, 0.95, 0.75, 0.05)
    if block_thr <= review_thr:
        st.sidebar.warning("BLOCK threshold should exceed REVIEW threshold.")
    st.sidebar.markdown("---")
    st.sidebar.info("Drag the 3D Threat Globe or 3D Risk Space to inspect transaction patterns in 3D.")

    components.html(
        build_cyber_3d_scene_html(
            decision=st.session_state["live_decision"],
            fraud_prob=st.session_state["live_prob"],
            total_txns=total_txns,
            fraud_count=fraud_txns,
        ),
        height=372,
    )

    tab_overview, tab_single, tab_batch = st.tabs([
        "3D Risk Space & Telemetry",
        "Single Transaction Scanner",
        "Batch CSV Threat Scan",
    ])

    with tab_overview:
        st.plotly_chart(load_3d_risk_figure(), use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            hourly = df.groupby("transaction_hour")["is_fraud"].mean().mul(100)
            fig_hr = px.area(
                x=hourly.index,
                y=hourly.values,
                labels={"x": "Hour (0-23)", "y": "Fraud Rate (%)"},
                title="Fraud Rate (%) by Transaction Hour",
                color_discrete_sequence=["#ff2a6d"],
            )
            fig_hr.update_layout(
                paper_bgcolor="rgba(6, 12, 28, 0.78)",
                plot_bgcolor="rgba(6, 12, 28, 0.78)",
                font=dict(color="#d9f8ff", family="JetBrains Mono, monospace"),
                height=310,
                margin=dict(l=20, r=20, t=42, b=20),
            )
            st.plotly_chart(fig_hr, use_container_width=True)
            st.plotly_chart(_cyber_bar(df.groupby("device_type")["is_fraud"].mean().mul(100), "Fraud Rate (%) by Device Type", "#00bbf9"), use_container_width=True)

        with col_b:
            st.plotly_chart(_cyber_bar(df.groupby("transaction_type")["is_fraud"].mean().mul(100), "Fraud Rate (%) by Transaction Type", "#00f5d4"), use_container_width=True)
            st.plotly_chart(_cyber_bar(df.groupby("authentication_method")["is_fraud"].mean().mul(100), "Fraud Rate (%) by Authentication Method", "#ffb703"), use_container_width=True)

        st.subheader("Active Cyber Rules Matrix")
        st.dataframe(get_rules_table(), use_container_width=True, hide_index=True)

    with tab_single:
        st.subheader("Live Transaction Risk Scanner")
        with st.form("single_txn_form"):
            c1, c2, c3 = st.columns(3)
            amount = c1.number_input("Transaction Amount", min_value=1.0, max_value=500000.0, value=18500.0, step=500.0)
            balance = c1.number_input("Account Balance", min_value=1.0, max_value=1000000.0, value=60000.0, step=1000.0)
            avg_7d = c1.number_input("7-Day Avg Amount", min_value=1.0, max_value=200000.0, value=3200.0, step=200.0)
            txn_type = c1.selectbox("Transaction Type", ["P2P_Transfer", "Merchant_Payment", "Bill_Payment", "Mobile_Topup", "Cash_Out"])
            merchant_cat = c1.selectbox("Merchant Category", ["Peer_Transfer", "Groceries", "Utilities", "Telecom", "Electronics", "Travel", "Restaurants", "Agent_Cash_Out"])

            device_type = c2.selectbox("Device Type", ["Android", "iOS", "Web_Wallet"])
            location = c2.selectbox("Location", ["Multan", "Lahore", "Karachi", "Islamabad", "Faisalabad", "Rawalpindi"])
            auth_method = c2.selectbox("Authentication Method", ["PIN", "Biometric", "OTP", "Password"])
            hour = c2.slider("Transaction Hour (0-23)", 0, 23, 2)
            is_weekend = c2.checkbox("Weekend Transaction", value=False)

            txns_10m = c3.number_input("Transactions in Last 10 Min", min_value=1, max_value=30, value=1)
            txns_24h = c3.number_input("Transactions in Last 24 Hours", min_value=1, max_value=100, value=3)
            failed_24h = c3.number_input("Failed Logins in Last 24 Hours", min_value=0, max_value=20, value=1)
            is_new_device = c3.checkbox("New Device Login", value=True)
            ip_risk = c3.checkbox("Suspicious IP / VPN Flag", value=False)

            submitted = st.form_submit_button("EXECUTE FRAUD SCAN")

        if submitted:
            row_df = build_single_transaction_df(
                amount, balance, txn_type, device_type, location, merchant_cat,
                auth_method, is_new_device, ip_risk, hour, is_weekend,
                txns_10m, txns_24h, avg_7d, failed_24h,
            )
            scored = predict_transactions(
                row_df, model_path=MODEL_PATH, review_threshold=review_thr, block_threshold=block_thr
            ).iloc[0]

            prob = float(scored["fraud_probability"])
            decision = scored["decision"]
            st.session_state["live_decision"] = decision
            st.session_state["live_prob"] = prob

            g_col, info_col = st.columns([1, 1.4])
            with g_col:
                st.plotly_chart(build_risk_gauge(prob, decision), use_container_width=True)
            with info_col:
                m1, m2 = st.columns(2)
                m1.metric("Fraud Probability", f"{prob * 100:.2f}%")
                m2.metric("Engine Decision", decision)
                st.markdown(f"**Triggered Rules:** `{scored['triggered_rules']}`")
                if decision == "BLOCK":
                    st.error(f"BLOCKED — {scored['explanation']}")
                elif decision == "REVIEW":
                    st.warning(f"FLAGGED FOR REVIEW — {scored['explanation']}")
                else:
                    st.success(f"APPROVED — {scored['explanation']}")

    with tab_batch:
        st.subheader("Upload Transaction CSV for Batch Cyber Scan")
        st.write(f"Required columns: `{', '.join(REQUIRED_INPUT_COLUMNS)}`")
        uploaded = st.file_uploader("Upload Transaction CSV", type=["csv"])
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
            try:
                scored_batch = predict_transactions(
                    batch_df, model_path=MODEL_PATH, review_threshold=review_thr, block_threshold=block_thr
                )
            except ValueError as exc:
                st.error(str(exc))
            else:
                flagged_cnt = int((scored_batch["decision"] != "APPROVE").sum())
                render_kpis(len(scored_batch), flagged_cnt, label_prefix="Scan ")

                dec_counts = scored_batch["decision"].value_counts()
                st.plotly_chart(_cyber_bar(dec_counts, "Batch Decision Distribution", "#00f5d4"), use_container_width=True)

                st.subheader("Intercepted & Flagged Transactions (REVIEW / BLOCK)")
                st.dataframe(
                    scored_batch[scored_batch["decision"] != "APPROVE"].sort_values("fraud_probability", ascending=False),
                    use_container_width=True,
                    hide_index=True,
                )
                st.download_button(
                    "Download Scored Predictions CSV",
                    data=scored_batch.to_csv(index=False).encode("utf-8"),
                    file_name="scored_wallet_transactions.csv",
                    mime="text/csv",
                )


if __name__ == "__main__":
    main()
