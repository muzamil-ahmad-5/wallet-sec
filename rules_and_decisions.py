"""Business rules, hybrid decision engine, and cost analysis for DS-505."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


COST_MISSED_FRAUD = 15000.0     # Loss from an undetected fraudulent transaction (FN)
COST_MANUAL_REVIEW = 350.0      # Operational cost of reviewing a flagged transaction
COST_FALSE_BLOCK = 1200.0       # Customer friction / lost business from blocking legit txn


@dataclass(frozen=True)
class BusinessRule:
    """Definition of a single domain fraud rule."""

    rule_id: str
    name: str
    condition_text: str
    action_hint: str
    reason: str
    false_positive_risk: str


RULES_CATALOG: List[BusinessRule] = [
    BusinessRule(
        rule_id="R1_VELOCITY_BURST",
        name="Velocity burst",
        condition_text="txns_last_10min >= 5",
        action_hint="BLOCK",
        reason="5 or more wallet transactions within 10 minutes",
        false_positive_risk="Low-Medium (legitimate rapid bill/top-up bursts)",
    ),
    BusinessRule(
        rule_id="R2_NEW_DEVICE",
        name="New device login",
        condition_text="is_new_device == True",
        action_hint="REVIEW",
        reason="Transaction initiated from an unrecognized/new device",
        false_positive_risk="Medium (users upgrading phones or switching to Web Wallet)",
    ),
    BusinessRule(
        rule_id="R3_LARGE_NIGHT_TXN",
        name="Large night-time transaction",
        condition_text="is_night == True and amount_to_avg_ratio >= 3.0",
        action_hint="REVIEW",
        reason="Night-time (22:00-05:59) transfer >= 3x account 7-day average",
        false_positive_risk="Low-Medium (emergency travel or late-night purchases)",
    ),
    BusinessRule(
        rule_id="R4_SUSPICIOUS_IP",
        name="Suspicious IP",
        condition_text="ip_risk_flag == True",
        action_hint="REVIEW",
        reason="Request originated from a flagged/VPN/proxy IP address",
        false_positive_risk="Medium (legitimate VPN users)",
    ),
    BusinessRule(
        rule_id="R5_MULTIPLE_FAILED_LOGINS",
        name="Multiple failed logins",
        condition_text="failed_logins_24h >= 3",
        action_hint="REVIEW",
        reason="3 or more failed login/PIN attempts in the past 24 hours",
        false_positive_risk="Low (occasional forgotten PIN)",
    ),
    BusinessRule(
        rule_id="R6_UNUSUALLY_LARGE_AMOUNT",
        name="Unusually large transaction amount",
        condition_text="amount_to_avg_ratio >= 4.0 or (transaction_amount / max(account_balance, 1)) >= 0.70",
        action_hint="REVIEW",
        reason="Amount >= 4x user 7-day average or >= 70% of wallet balance",
        false_positive_risk="Medium (rare high-value electronics or travel spend)",
    ),
]


def get_rules_table() -> pd.DataFrame:
    """Return the structured business rules table for reporting."""
    return pd.DataFrame([
        {
            "Rule ID": r.rule_id,
            "Rule Name": r.name,
            "Condition": r.condition_text,
            "Default Action": r.action_hint,
            "Reason": r.reason,
            "False-Positive Risk": r.false_positive_risk,
        }
        for r in RULES_CATALOG
    ])


def evaluate_row_rules(row: pd.Series) -> Tuple[List[str], List[str]]:
    """Evaluate all six business rules on one transaction row."""
    triggered_ids: List[str] = []
    reasons: List[str] = []

    txns_10m = float(row.get("txns_last_10min", 1))
    is_new_dev = bool(row.get("is_new_device", False))
    is_night = bool(row.get("is_night", False))
    ratio_avg = float(row.get("amount_to_avg_ratio", 1.0))
    ip_risk = bool(row.get("ip_risk_flag", False))
    failed_24h = float(row.get("failed_logins_24h", 0))
    amount = float(row.get("transaction_amount", 0.0))
    balance = max(float(row.get("account_balance", 1.0)), 1.0)
    balance_ratio = amount / balance

    checks = [
        (txns_10m >= 5, RULES_CATALOG[0]),
        (is_new_dev, RULES_CATALOG[1]),
        (is_night and ratio_avg >= 3.0, RULES_CATALOG[2]),
        (ip_risk, RULES_CATALOG[3]),
        (failed_24h >= 3, RULES_CATALOG[4]),
        (ratio_avg >= 4.0 or balance_ratio >= 0.70, RULES_CATALOG[5]),
    ]
    for matched, rule in checks:
        if matched:
            triggered_ids.append(rule.rule_id)
            reasons.append(rule.reason)
    return triggered_ids, reasons


def decide_transaction(
    fraud_prob: float,
    row: pd.Series,
    review_threshold: float = 0.20,
    block_threshold: float = 0.75,
) -> Tuple[str, str, str]:
    """Combine model probability and business rules into APPROVE, REVIEW, or BLOCK."""
    triggered_ids, reasons = evaluate_row_rules(row)
    n_rules = len(triggered_ids)

    velocity_severe = ("R1_VELOCITY_BURST" in triggered_ids) and float(row.get("amount_to_avg_ratio", 1.0)) >= 1.2
    high_risk_combo = n_rules >= 2 and fraud_prob >= review_threshold

    if fraud_prob >= block_threshold or high_risk_combo or (velocity_severe and fraud_prob >= 0.35):
        decision = "BLOCK"
    elif fraud_prob >= review_threshold or n_rules >= 2 or (n_rules == 1 and fraud_prob >= 0.10):
        decision = "REVIEW"
    else:
        decision = "APPROVE"

    rules_str = "; ".join(triggered_ids) if triggered_ids else "NONE"
    if decision == "APPROVE":
        explanation = f"Low model risk (p={fraud_prob:.3f})" + (
            f"; minor rule note: {'; '.join(reasons)}" if reasons else "; no rules triggered"
        )
    else:
        rule_part = "; ".join(reasons) if reasons else "Elevated ML risk score"
        explanation = f"Model p={fraud_prob:.3f} | {rule_part}"

    return decision, rules_str, explanation


def apply_decision_engine(
    df: pd.DataFrame,
    probabilities: np.ndarray,
    review_threshold: float = 0.20,
    block_threshold: float = 0.75,
) -> pd.DataFrame:
    """Apply the hybrid decision engine across a DataFrame of transactions."""
    decisions: List[str] = []
    rule_lists: List[str] = []
    explanations: List[str] = []

    for idx, prob in enumerate(probabilities):
        decision, rules_str, explanation = decide_transaction(
            float(prob),
            df.iloc[idx],
            review_threshold=review_threshold,
            block_threshold=block_threshold,
        )
        decisions.append(decision)
        rule_lists.append(rules_str)
        explanations.append(explanation)

    return pd.DataFrame({
        "fraud_probability": np.round(probabilities, 6),
        "decision": decisions,
        "triggered_rules": rule_lists,
        "explanation": explanations,
    }, index=df.index)


def sweep_threshold_costs(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute binary alert cost across probability thresholds to justify threshold choice."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)

    rows: List[Dict[str, float]] = []
    y_arr = np.asarray(y_true, dtype=int)
    for thr in thresholds:
        flagged = (probabilities >= thr).astype(int)
        fn = int(((y_arr == 1) & (flagged == 0)).sum())
        fp = int(((y_arr == 0) & (flagged == 1)).sum())
        tp = int(((y_arr == 1) & (flagged == 1)).sum())
        total_cost = fn * COST_MISSED_FRAUD + fp * COST_MANUAL_REVIEW
        recall = tp / max(int((y_arr == 1).sum()), 1)
        precision = tp / max(tp + fp, 1)
        rows.append({
            "threshold": float(thr),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "missed_fraud_cost": fn * COST_MISSED_FRAUD,
            "review_cost": fp * COST_MANUAL_REVIEW,
            "total_cost": total_cost,
        })
    return pd.DataFrame(rows)


def compute_hybrid_cost(y_true: np.ndarray, decisions: pd.Series) -> Dict[str, float]:
    """Evaluate total fraud loss and operational review/block cost for 3-way decisions."""
    y_arr = np.asarray(y_true, dtype=int)
    dec = decisions.to_numpy()

    missed_fraud = int(((y_arr == 1) & (dec == "APPROVE")).sum())
    caught_fraud = int(((y_arr == 1) & (dec != "APPROVE")).sum())
    legit_reviewed = int(((y_arr == 0) & (dec == "REVIEW")).sum())
    legit_blocked = int(((y_arr == 0) & (dec == "BLOCK")).sum())
    total_reviewed = int((dec == "REVIEW").sum())
    total_blocked = int((dec == "BLOCK").sum())

    total_cost = (
        missed_fraud * COST_MISSED_FRAUD
        + total_reviewed * COST_MANUAL_REVIEW
        + legit_blocked * COST_FALSE_BLOCK
    )
    return {
        "total_transactions": len(y_arr),
        "fraud_total": int((y_arr == 1).sum()),
        "fraud_caught": caught_fraud,
        "fraud_missed": missed_fraud,
        "fraud_capture_rate": round(caught_fraud / max(int((y_arr == 1).sum()), 1), 4),
        "reviewed_count": total_reviewed,
        "blocked_count": total_blocked,
        "approved_count": int((dec == "APPROVE").sum()),
        "legit_reviewed": legit_reviewed,
        "legit_blocked": legit_blocked,
        "total_cost": total_cost,
    }
