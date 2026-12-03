"""Score new mobile wallet transactions CSV using the trained pipeline and rules."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from preprocessing import TARGET_COL  # noqa: E402
from rules_and_decisions import apply_decision_engine  # noqa: E402


REQUIRED_INPUT_COLUMNS = [
    "transaction_id",
    "account_id",
    "timestamp",
    "transaction_amount",
    "account_balance",
    "transaction_type",
    "device_type",
    "location",
    "merchant_category",
    "authentication_method",
    "is_new_device",
    "ip_risk_flag",
    "is_night",
    "is_weekend",
    "transaction_hour",
    "txns_last_10min",
    "txns_last_24h",
    "avg_amount_7d",
    "amount_to_avg_ratio",
    "failed_logins_24h",
]


def predict_transactions(
    df: pd.DataFrame,
    model_path: Path | None = None,
    review_threshold: float = 0.20,
    block_threshold: float = 0.75,
) -> pd.DataFrame:
    """Score transactions using the saved Scikit-learn pipeline and hybrid rules engine."""
    missing = [col for col in REQUIRED_INPUT_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")

    resolved_model = model_path or (PROJECT_ROOT / "models" / "random_forest.joblib")
    if not resolved_model.exists():
        raise FileNotFoundError(f"Trained model file not found: {resolved_model}")

    pipeline = joblib.load(resolved_model)
    feature_df = df.drop(columns=[TARGET_COL], errors="ignore")
    fraud_probs = pipeline.predict_proba(feature_df)[:, 1]

    decision_df = apply_decision_engine(
        feature_df,
        fraud_probs,
        review_threshold=review_threshold,
        block_threshold=block_threshold,
    )

    output_df = pd.concat(
        [
            df[["transaction_id", "account_id", "timestamp", "transaction_amount"]].reset_index(drop=True),
            decision_df.reset_index(drop=True),
        ],
        axis=1,
    )
    return output_df


def main() -> None:
    """CLI entry point to score a CSV file of mobile wallet transactions."""
    default_model = PROJECT_ROOT / "models" / "random_forest.joblib"
    parser = argparse.ArgumentParser(description="Score Mobile Wallet transactions for fraud.")
    parser.add_argument("--input", type=Path, required=True, help="Path to input transactions CSV")
    parser.add_argument("--output", type=Path, required=True, help="Path to write scored predictions CSV")
    parser.add_argument("--model", type=Path, default=default_model, help="Path to saved joblib pipeline")
    parser.add_argument("--review-threshold", type=float, default=0.20, help="Probability threshold for REVIEW")
    parser.add_argument("--block-threshold", type=float, default=0.75, help="Probability threshold for BLOCK")
    args = parser.parse_args()

    input_df = pd.read_csv(args.input)
    scored_df = predict_transactions(
        input_df,
        model_path=args.model,
        review_threshold=args.review_threshold,
        block_threshold=args.block_threshold,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scored_df.to_csv(args.output, index=False)

    counts = scored_df["decision"].value_counts().to_dict()
    print(f"Scored {len(scored_df):,} transactions -> {args.output}")
    print(f"Decision summary: {counts}")


if __name__ == "__main__":
    main()
