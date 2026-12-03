"""Seeded synthetic dataset generator for DS-505 Mobile Wallet Fraud Detection.

Generates realistic mobile wallet transactions with a configurable 1%-3% fraud
rate and four fraud patterns (including the three compulsory Scenario 1
patterns: velocity bursts >= 5 transfers in 10 minutes, new-device logins, and
large night-time transfers), plus realistic legitimate look-alikes.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


CITIES = ["Multan", "Lahore", "Karachi", "Islamabad", "Faisalabad", "Rawalpindi"]
DEVICES = ["Android", "iOS", "Web_Wallet"]
TXN_TYPES = ["P2P_Transfer", "Merchant_Payment", "Bill_Payment", "Mobile_Topup", "Cash_Out"]
AUTH_METHODS = ["PIN", "Biometric", "OTP", "Password"]
NIGHT_HOURS = [22, 23, 0, 1, 2, 3, 4, 5]

TYPE_TO_MERCHANT = {
    "P2P_Transfer": "Peer_Transfer",
    "Merchant_Payment": None,  # sampled from retail categories
    "Bill_Payment": "Utilities",
    "Mobile_Topup": "Telecom",
    "Cash_Out": "Agent_Cash_Out",
}
MERCHANT_SUBTYPES = ["Groceries", "Electronics", "Travel", "Restaurants"]


def _build_account_profiles(n_accounts: int, rng: np.random.Generator) -> pd.DataFrame:
    """Create stable per-account baselines (home city, primary device, typical amount)."""
    account_ids = [f"WALLET_{i:04d}" for i in range(1, n_accounts + 1)]
    return pd.DataFrame({
        "account_id": account_ids,
        "home_city": rng.choice(CITIES, size=n_accounts, p=[0.20, 0.25, 0.25, 0.12, 0.10, 0.08]),
        "primary_device": rng.choice(["Android", "iOS"], size=n_accounts, p=[0.74, 0.26]),
        "typical_amount": rng.lognormal(mean=np.log(3200), sigma=0.55, size=n_accounts).round(2),
        "base_balance": rng.uniform(12000, 220000, size=n_accounts).round(2),
    })


def _sample_daytime_weighted_hours(size: int, rng: np.random.Generator) -> np.ndarray:
    """Sample transaction hours with realistic daytime peak and lower night volume."""
    hour_weights = np.array([
        0.012, 0.008, 0.006, 0.006, 0.008, 0.015,
        0.025, 0.040, 0.055, 0.065, 0.070, 0.072,
        0.075, 0.070, 0.065, 0.062, 0.060, 0.062,
        0.065, 0.060, 0.052, 0.042, 0.032, 0.023,
    ])
    hour_weights /= hour_weights.sum()
    return rng.choice(np.arange(24), size=size, p=hour_weights)


def _generate_timestamps(
    n_rows: int,
    hours: np.ndarray,
    start_date: pd.Timestamp,
    n_days: int,
    rng: np.random.Generator,
) -> pd.DatetimeIndex:
    """Combine random day offsets with specified hours and random minutes/seconds."""
    day_offsets = rng.integers(0, n_days, size=n_rows)
    minutes = rng.integers(0, 60, size=n_rows)
    seconds = rng.integers(0, 60, size=n_rows)
    deltas = (
        pd.to_timedelta(day_offsets, unit="D")
        + pd.to_timedelta(hours, unit="h")
        + pd.to_timedelta(minutes, unit="m")
        + pd.to_timedelta(seconds, unit="s")
    )
    return start_date + deltas


def _make_base_rows(
    n_rows: int,
    profiles: pd.DataFrame,
    start_date: pd.Timestamp,
    n_days: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate legitimate baseline mobile wallet transactions with look-alike noise."""
    acct_idx = rng.integers(0, len(profiles), size=n_rows)
    chosen = profiles.iloc[acct_idx].reset_index(drop=True)

    hours = _sample_daytime_weighted_hours(n_rows, rng)
    timestamps = _generate_timestamps(n_rows, hours, start_date, n_days, rng)

    txn_types = rng.choice(TXN_TYPES, size=n_rows, p=[0.32, 0.28, 0.16, 0.14, 0.10])
    merchant_cats = np.where(
        txn_types == "Merchant_Payment",
        rng.choice(MERCHANT_SUBTYPES, size=n_rows),
        pd.Series(txn_types).map(TYPE_TO_MERCHANT).to_numpy(),
    )

    is_new_device = rng.random(n_rows) < 0.035
    device_type = np.where(
        is_new_device,
        rng.choice(DEVICES, size=n_rows, p=[0.45, 0.25, 0.30]),
        np.where(rng.random(n_rows) < 0.06, "Web_Wallet", chosen["primary_device"].to_numpy()),
    )

    travel_mask = rng.random(n_rows) < 0.12
    location = np.where(travel_mask, rng.choice(CITIES, size=n_rows), chosen["home_city"].to_numpy())

    auth_method = rng.choice(AUTH_METHODS, size=n_rows, p=[0.42, 0.38, 0.14, 0.06])
    ip_risk_flag = rng.random(n_rows) < 0.025
    failed_logins = rng.choice([0, 1, 2, 3], size=n_rows, p=[0.90, 0.075, 0.02, 0.005])

    amount_mult = rng.lognormal(mean=0.0, sigma=0.45, size=n_rows)
    # Legitimate large night-time look-alikes (~2% of night transactions)
    is_night = np.isin(hours, NIGHT_HOURS)
    legit_large_night = is_night & (rng.random(n_rows) < 0.02)
    amount_mult = np.where(legit_large_night, rng.uniform(2.6, 4.4, size=n_rows), amount_mult)

    amounts = np.clip(chosen["typical_amount"].to_numpy() * amount_mult, 50.0, 180000.0).round(2)
    balances = np.maximum(chosen["base_balance"].to_numpy() * rng.uniform(0.55, 1.35, size=n_rows), amounts + 250.0).round(2)

    return pd.DataFrame({
        "account_id": chosen["account_id"].to_numpy(),
        "timestamp": timestamps,
        "transaction_amount": amounts,
        "account_balance": balances,
        "transaction_type": txn_types,
        "device_type": device_type,
        "location": location,
        "merchant_category": merchant_cats,
        "authentication_method": auth_method,
        "is_new_device": is_new_device,
        "ip_risk_flag": ip_risk_flag,
        "failed_logins_24h": failed_logins,
        "is_fraud": np.zeros(n_rows, dtype=int),
        "_account_avg_baseline": chosen["typical_amount"].to_numpy(),
    })


def _append_legit_mini_bursts(
    n_bursts: int,
    profiles: pd.DataFrame,
    start_date: pd.Timestamp,
    n_days: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Create legitimate rapid multi-payment bursts (false-positive trap for naive rules)."""
    rows = []
    chosen_accts = profiles.sample(n=n_bursts, replace=True, random_state=int(rng.integers(0, 1_000_000)))
    for _, acct in chosen_accts.iterrows():
        burst_len = int(rng.integers(4, 6))  # 4 or 5 rapid small utility/topup txns
        base_hour = int(rng.integers(9, 21))
        base_ts = _generate_timestamps(1, np.array([base_hour]), start_date, n_days, rng)[0]
        offsets = np.cumsum(rng.integers(35, 125, size=burst_len))
        for sec in offsets:
            t_type = rng.choice(["Bill_Payment", "Mobile_Topup", "Merchant_Payment"])
            m_cat = rng.choice(MERCHANT_SUBTYPES) if t_type == "Merchant_Payment" else TYPE_TO_MERCHANT[t_type]
            amt = float(np.clip(acct["typical_amount"] * rng.uniform(0.2, 0.75), 80.0, 8000.0))
            rows.append({
                "account_id": acct["account_id"],
                "timestamp": base_ts + pd.Timedelta(seconds=int(sec)),
                "transaction_amount": round(amt, 2),
                "account_balance": round(float(acct["base_balance"]) * float(rng.uniform(0.6, 1.2)), 2),
                "transaction_type": t_type,
                "device_type": acct["primary_device"],
                "location": acct["home_city"],
                "merchant_category": m_cat,
                "authentication_method": rng.choice(["PIN", "Biometric"]),
                "is_new_device": False,
                "ip_risk_flag": False,
                "failed_logins_24h": 0,
                "is_fraud": 0,
                "_account_avg_baseline": float(acct["typical_amount"]),
            })
    return pd.DataFrame(rows)


def _generate_fraud_transactions(
    target_fraud: int,
    profiles: pd.DataFrame,
    start_date: pd.Timestamp,
    n_days: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate four distinct mobile wallet fraud patterns totaling target_fraud rows."""
    rows = []

    # Pattern 1: Velocity burst (>= 5 transfers within 10 minutes), ~35% of fraud
    n_burst_target = int(round(target_fraud * 0.35))
    burst_count = 0
    while burst_count < n_burst_target:
        acct = profiles.sample(n=1, random_state=int(rng.integers(0, 1_000_000))).iloc[0]
        burst_len = min(int(rng.integers(5, 8)), max(5, n_burst_target - burst_count))
        if burst_count + burst_len > n_burst_target + 4:
            burst_len = max(5, n_burst_target - burst_count)
        hour = int(rng.choice(np.arange(24)))
        base_ts = _generate_timestamps(1, np.array([hour]), start_date, n_days, rng)[0]
        offsets = np.cumsum(rng.integers(20, 75, size=burst_len))  # <= ~525s < 10 min
        use_new_dev = bool(rng.random() < 0.55)
        use_ip_risk = bool(rng.random() < 0.60)
        burst_city = rng.choice(CITIES) if rng.random() < 0.5 else acct["home_city"]
        for sec in offsets:
            t_type = rng.choice(["P2P_Transfer", "Cash_Out"], p=[0.75, 0.25])
            amt = float(np.clip(acct["typical_amount"] * rng.uniform(1.4, 3.8), 1500.0, 95000.0))
            rows.append({
                "account_id": acct["account_id"],
                "timestamp": base_ts + pd.Timedelta(seconds=int(sec)),
                "transaction_amount": round(amt, 2),
                "account_balance": round(max(float(acct["base_balance"]), amt + 1000.0), 2),
                "transaction_type": t_type,
                "device_type": rng.choice(DEVICES) if use_new_dev else acct["primary_device"],
                "location": burst_city,
                "merchant_category": TYPE_TO_MERCHANT[t_type],
                "authentication_method": rng.choice(["OTP", "PIN", "Password"]),
                "is_new_device": use_new_dev,
                "ip_risk_flag": use_ip_risk,
                "failed_logins_24h": int(rng.choice([0, 1, 2, 3], p=[0.35, 0.35, 0.20, 0.10])),
                "is_fraud": 1,
                "_account_avg_baseline": float(acct["typical_amount"]),
            })
        burst_count += burst_len

    remaining = max(0, target_fraud - len(rows))
    n_new_dev = int(round(remaining * 0.38))
    n_night = int(round(remaining * 0.38))
    n_stealth = max(0, remaining - n_new_dev - n_night)

    # Pattern 2: New-device login takeover
    for _ in range(n_new_dev):
        acct = profiles.iloc[int(rng.integers(0, len(profiles))) ]
        hour = int(_sample_daytime_weighted_hours(1, rng)[0])
        ts = _generate_timestamps(1, np.array([hour]), start_date, n_days, rng)[0]
        t_type = rng.choice(["P2P_Transfer", "Cash_Out", "Merchant_Payment"], p=[0.55, 0.30, 0.15])
        m_cat = rng.choice(MERCHANT_SUBTYPES) if t_type == "Merchant_Payment" else TYPE_TO_MERCHANT[t_type]
        amt = float(np.clip(acct["typical_amount"] * rng.uniform(2.1, 5.2), 2500.0, 150000.0))
        rows.append({
            "account_id": acct["account_id"],
            "timestamp": ts,
            "transaction_amount": round(amt, 2),
            "account_balance": round(max(float(acct["base_balance"]), amt + 1500.0), 2),
            "transaction_type": t_type,
            "device_type": rng.choice(["Web_Wallet", "Android", "iOS"], p=[0.50, 0.35, 0.15]),
            "location": rng.choice(CITIES) if rng.random() < 0.65 else acct["home_city"],
            "merchant_category": m_cat,
            "authentication_method": rng.choice(["OTP", "Password", "PIN"], p=[0.45, 0.35, 0.20]),
            "is_new_device": True,
            "ip_risk_flag": bool(rng.random() < 0.62),
            "failed_logins_24h": int(rng.choice([1, 2, 3, 4], p=[0.35, 0.35, 0.20, 0.10])),
            "is_fraud": 1,
            "_account_avg_baseline": float(acct["typical_amount"]),
        })

    # Pattern 3: Large night-time transfers
    for _ in range(n_night):
        acct = profiles.iloc[int(rng.integers(0, len(profiles)))]
        hour = int(rng.choice(NIGHT_HOURS))
        ts = _generate_timestamps(1, np.array([hour]), start_date, n_days, rng)[0]
        t_type = rng.choice(["P2P_Transfer", "Cash_Out"], p=[0.70, 0.30])
        amt = float(np.clip(acct["typical_amount"] * rng.uniform(3.2, 7.5), 6000.0, 180000.0))
        rows.append({
            "account_id": acct["account_id"],
            "timestamp": ts,
            "transaction_amount": round(amt, 2),
            "account_balance": round(max(float(acct["base_balance"]), amt + 2000.0), 2),
            "transaction_type": t_type,
            "device_type": rng.choice(DEVICES) if rng.random() < 0.40 else acct["primary_device"],
            "location": rng.choice(CITIES) if rng.random() < 0.45 else acct["home_city"],
            "merchant_category": TYPE_TO_MERCHANT[t_type],
            "authentication_method": rng.choice(AUTH_METHODS, p=[0.35, 0.15, 0.35, 0.15]),
            "is_new_device": bool(rng.random() < 0.30),
            "ip_risk_flag": bool(rng.random() < 0.45),
            "failed_logins_24h": int(rng.choice([0, 1, 2], p=[0.45, 0.35, 0.20])),
            "is_fraud": 1,
            "_account_avg_baseline": float(acct["typical_amount"]),
        })

    # Pattern 4: Stealth / normal-looking fraud (non-trivial overlap)
    for _ in range(n_stealth):
        acct = profiles.iloc[int(rng.integers(0, len(profiles)))]
        hour = int(_sample_daytime_weighted_hours(1, rng)[0])
        ts = _generate_timestamps(1, np.array([hour]), start_date, n_days, rng)[0]
        t_type = rng.choice(TXN_TYPES, p=[0.45, 0.25, 0.10, 0.05, 0.15])
        m_cat = rng.choice(MERCHANT_SUBTYPES) if t_type == "Merchant_Payment" else TYPE_TO_MERCHANT[t_type]
        amt = float(np.clip(acct["typical_amount"] * rng.uniform(1.15, 2.35), 400.0, 45000.0))
        rows.append({
            "account_id": acct["account_id"],
            "timestamp": ts,
            "transaction_amount": round(amt, 2),
            "account_balance": round(max(float(acct["base_balance"]), amt + 800.0), 2),
            "transaction_type": t_type,
            "device_type": acct["primary_device"],
            "location": acct["home_city"],
            "merchant_category": m_cat,
            "authentication_method": rng.choice(["PIN", "Biometric", "OTP"], p=[0.45, 0.35, 0.20]),
            "is_new_device": False,
            "ip_risk_flag": bool(rng.random() < 0.35),
            "failed_logins_24h": int(rng.choice([0, 1, 2], p=[0.40, 0.45, 0.15])),
            "is_fraud": 1,
            "_account_avg_baseline": float(acct["typical_amount"]),
        })

    return pd.DataFrame(rows)


def _compute_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute exact per-account rolling velocity and trailing 7-day average features."""
    df = df.sort_values(["account_id", "timestamp"]).reset_index(drop=True)

    n = len(df)
    txns_10min = np.ones(n, dtype=int)
    txns_24h = np.ones(n, dtype=int)
    avg_7d = np.zeros(n, dtype=float)

    ts_sec = (df["timestamp"] - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy(dtype=np.int64)
    amounts = df["transaction_amount"].to_numpy()
    baselines = df["_account_avg_baseline"].to_numpy()

    for _, idx in df.groupby("account_id", sort=False).groups.items():
        pos = np.asarray(list(idx), dtype=int)
        left_10m = 0
        left_24h = 0
        left_7d = 0
        running_7d_sum = 0.0

        for right in range(len(pos)):
            cur_i = pos[right]
            cur_t = ts_sec[cur_i]

            while cur_t - ts_sec[pos[left_10m]] > 600:
                left_10m += 1
            while cur_t - ts_sec[pos[left_24h]] > 86400:
                left_24h += 1
            while left_7d < right and cur_t - ts_sec[pos[left_7d]] > 7 * 86400:
                running_7d_sum -= amounts[pos[left_7d]]
                left_7d += 1

            txns_10min[cur_i] = right - left_10m + 1
            txns_24h[cur_i] = right - left_24h + 1
            prior_count = right - left_7d
            avg_7d[cur_i] = (running_7d_sum / prior_count) if prior_count > 0 else baselines[cur_i]

            running_7d_sum += amounts[cur_i]

    df["transaction_hour"] = df["timestamp"].dt.hour.astype(int)
    df["is_night"] = df["transaction_hour"].isin(NIGHT_HOURS)
    df["is_weekend"] = df["timestamp"].dt.dayofweek >= 5
    df["txns_last_10min"] = txns_10min
    df["txns_last_24h"] = txns_24h
    df["avg_amount_7d"] = np.round(avg_7d, 2)
    df["amount_to_avg_ratio"] = np.round(df["transaction_amount"] / np.maximum(df["avg_amount_7d"], 1.0), 3)
    return df


def generate_mobile_wallet_dataset(
    n_transactions: int = 30000,
    n_accounts: int = 500,
    fraud_rate: float = 0.02,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a seeded, DS-505-compliant synthetic Mobile Wallet dataset.

    Parameters
    ----------
    n_transactions : int
        Total number of transactions to generate (must be >= 20,000).
    n_accounts : int
        Number of unique wallet accounts (must be >= 100).
    fraud_rate : float
        Target fraction of fraudulent transactions (must be in [0.01, 0.03]).
    seed : int
        Random seed for exact reproducibility.
    """
    if n_transactions < 20000:
        raise ValueError("n_transactions must be at least 20,000.")
    if n_accounts < 100:
        raise ValueError("n_accounts must be at least 100.")
    if not (0.01 <= fraud_rate <= 0.03):
        raise ValueError("fraud_rate must be between 0.01 and 0.03.")

    rng = np.random.default_rng(seed)
    start_date = pd.Timestamp("2025-01-01 00:00:00")
    n_days = 90

    profiles = _build_account_profiles(n_accounts, rng)
    target_fraud = int(round(n_transactions * fraud_rate))

    fraud_df = _generate_fraud_transactions(target_fraud, profiles, start_date, n_days, rng)
    legit_bursts_df = _append_legit_mini_bursts(18, profiles, start_date, n_days, rng)

    n_legit_base = n_transactions - len(fraud_df) - len(legit_bursts_df)
    if n_legit_base < 0:
        raise ValueError("n_transactions is too small for the requested fraud + burst counts.")

    legit_base_df = _make_base_rows(n_legit_base, profiles, start_date, n_days, rng)
    combined = pd.concat([legit_base_df, legit_bursts_df, fraud_df], ignore_index=True)

    combined = _compute_temporal_features(combined)

    # Sort chronologically for clean operational ordering and assign sequential IDs
    combined = combined.sort_values("timestamp").reset_index(drop=True)
    combined.insert(0, "transaction_id", [f"TXN_{i:06d}" for i in range(1, len(combined) + 1)])
    combined = combined.drop(columns=["_account_avg_baseline"])

    ordered_cols = [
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
        "is_fraud",
    ]
    combined = combined[ordered_cols]

    actual_rate = float(combined["is_fraud"].mean())
    assert 0.01 <= actual_rate <= 0.03, f"Fraud rate {actual_rate:.4f} outside [0.01, 0.03]"
    return combined


def main() -> None:
    """CLI entry point to generate and save the synthetic mobile wallet dataset."""
    project_root = Path(__file__).resolve().parent.parent
    default_out = project_root / "dataset" / "mobile_wallet_transactions.csv"

    parser = argparse.ArgumentParser(description="Generate synthetic Mobile Wallet dataset.")
    parser.add_argument("--rows", type=int, default=30000, help="Number of transactions (>= 20000)")
    parser.add_argument("--accounts", type=int, default=500, help="Number of unique accounts (>= 100)")
    parser.add_argument("--fraud-rate", type=float, default=0.02, help="Target fraud rate in [0.01, 0.03]")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", type=Path, default=default_out, help="Output CSV path")
    args = parser.parse_args()

    df = generate_mobile_wallet_dataset(
        n_transactions=args.rows,
        n_accounts=args.accounts,
        fraud_rate=args.fraud_rate,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    fraud_cnt = int(df["is_fraud"].sum())
    print(
        f"Saved {len(df):,} rows x {df.shape[1]} columns to {args.output} "
        f"({df['account_id'].nunique()} accounts, {fraud_cnt} fraud = {fraud_cnt / len(df) * 100:.2f}%)"
    )


if __name__ == "__main__":
    main()
