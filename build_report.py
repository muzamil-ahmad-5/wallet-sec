"""Build the final DS-505 academic PDF report using ReportLab."""

from __future__ import annotations

from pathlib import Path
from typing import List
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLOTS_WALLET = PROJECT_ROOT / "plots" / "mobile_wallet"
OUTPUT_PDF = PROJECT_ROOT / "report" / "DS505_Mobile_Wallet_Fraud_Detection_Report.pdf"


def _styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="CoverTitle",
        fontSize=22,
        leading=28,
        alignment=1,
        spaceAfter=14,
        textColor=colors.HexColor("#1a365d"),
        fontName="Helvetica-Bold",
    ))
    styles.add(ParagraphStyle(
        name="CoverSub",
        fontSize=12,
        leading=17,
        alignment=1,
        spaceAfter=8,
        textColor=colors.HexColor("#2d3748"),
    ))
    styles.add(ParagraphStyle(
        name="SectionHead",
        fontSize=14,
        leading=18,
        spaceBefore=12,
        spaceAfter=6,
        textColor=colors.HexColor("#1a365d"),
        fontName="Helvetica-Bold",
    ))
    styles.add(ParagraphStyle(
        name="Body",
        fontSize=10,
        leading=14,
        spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="Cell",
        fontSize=8.5,
        leading=11,
    ))
    styles.add(ParagraphStyle(
        name="CellBold",
        fontSize=8.5,
        leading=11,
        fontName="Helvetica-Bold",
        textColor=colors.white,
    ))
    styles.add(ParagraphStyle(
        name="Caption",
        fontSize=8.5,
        leading=11,
        alignment=1,
        spaceBefore=3,
        spaceAfter=10,
        textColor=colors.HexColor("#4a5568"),
    ))
    return styles


def _styled_table(rows: List[List[str]], col_widths: List[float], styles) -> Table:
    """Create a cleanly wrapped ReportLab table."""
    formatted = []
    for r_idx, row in enumerate(rows):
        style = styles["CellBold"] if r_idx == 0 else styles["Cell"]
        formatted.append([Paragraph(str(cell), style) for cell in row])
    tbl = Table(formatted, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a365d")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7fafc")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return tbl


def _add_plot(story: list, img_path: Path, caption: str, styles, width_in: float = 5.8, height_in: float = 2.9) -> None:
    """Embed an existing PNG plot with its caption."""
    if img_path.exists():
        story.append(Image(str(img_path), width=width_in * inch, height=height_in * inch, kind="proportional"))
        story.append(Paragraph(caption, styles["Caption"]))


def build_report() -> Path:
    """Generate the 20-section DS-505 academic PDF report."""
    OUTPUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUTPUT_PDF),
        pagesize=A4,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="DS-505 Mobile Wallet Fraud and Suspicious Transaction Detection",
    )
    styles = _styles()
    story = []

    # 1. Cover Page
    story.append(Spacer(1, 1.3 * inch))
    story.append(Paragraph("Fraud and Suspicious Transaction Detection", styles["CoverTitle"]))
    story.append(Paragraph("Mobile Wallet Application Scenario", styles["CoverTitle"]))
    story.append(Spacer(1, 0.35 * inch))
    story.append(Paragraph("<b>Course:</b> DS-505 Data Mining", styles["CoverSub"]))
    story.append(Paragraph("<b>Institution:</b> MNS University of Agriculture, Multan", styles["CoverSub"]))
    story.append(Paragraph("<b>Submitted By:</b> [Student Name] | <b>Roll No:</b> [Roll No]", styles["CoverSub"]))
    story.append(Paragraph("<b>Repository:</b> DS-505-project-[roll-no] (See README Git Commit Plan)", styles["CoverSub"]))
    story.append(Paragraph("<b>Submission Date:</b> November 30, 2026", styles["CoverSub"]))
    story.append(Spacer(1, 0.4 * inch))
    story.append(Paragraph(
        "Technology Stack: Python 3.14.3, Pandas 3.0.3, NumPy 2.4.6, Scikit-learn 1.9.0, "
        "Joblib 1.5.3, Streamlit 1.66.1, Pytest 9.1.1, ReportLab 5.1.0",
        styles["CoverSub"],
    ))
    story.append(PageBreak())

    # 2. Abstract
    story.append(Paragraph("1. Abstract", styles["SectionHead"]))
    story.append(Paragraph(
        "Digital mobile wallets process thousands of real-time peer-to-peer transfers, bill payments, and "
        "cash-outs daily, creating severe financial exposure when compromised accounts are drained through "
        "rapid automated bursts or unauthorized device logins. This project designs, implements, and evaluates "
        "an end-to-end fraud and suspicious transaction detection system for a Mobile Wallet Application. "
        "After auditing the initial supplied dataset (synthetic_fraud_prepared_dataset.csv) and identifying a "
        "32.134% fraud rate and missing mobile-wallet patterns, we built a reproducible seeded data generator "
        "(seed=42) producing 30,000 transactions across 500 accounts at a compliant 2.00% fraud rate. "
        "Using leak-free Scikit-learn Pipelines and ColumnTransformers, we trained Logistic Regression, "
        "Decision Tree, Random Forest, and Isolation Forest models across stratified and chronological 80/20 splits. "
        "Random Forest achieved 0.8387 PR-AUC (Stratified) and 0.8656 PR-AUC (Chronological). Combining "
        "cost-tuned probability thresholds (review >= 0.20, block >= 0.75) with six domain rules reduced total "
        "fraud and review cost on the held-out test set from 1,800,000 to 280,200 (90.83% fraud capture).",
        styles["Body"],
    ))

    # 3. Introduction
    story.append(Paragraph("2. Introduction", styles["SectionHead"]))
    story.append(Paragraph(
        "Fraud detection in financial transaction streams is a classic imbalanced classification and anomaly "
        "detection problem. Unlike balanced datasets where accuracy is informative, mobile wallet fraud "
        "typically represents 1% to 3% of total volume. A naive model predicting every transaction legitimate "
        "achieves 98% accuracy while missing 100% of fraud losses. Therefore, effective fraud systems require "
        "domain-specific behavioral features, strict prevention of temporal and target leakage, precision-recall "
        "evaluation, operational cost modeling, and interpretable action tiers (Approve, Review, Block).",
        styles["Body"],
    ))

    # 4. Problem Statement
    story.append(Paragraph("3. Problem Statement", styles["SectionHead"]))
    story.append(Paragraph(
        "Given a stream of mobile wallet transactions containing transaction amounts, balances, channel types, "
        "device/authentication metadata, and per-account rolling velocity histories, the objective is to accurately "
        "score fraud probability and classify every transaction into APPROVE, REVIEW, or BLOCK while minimizing "
        "combined financial losses from undetected fraud and operational friction from manual reviews and false blocks.",
        styles["Body"],
    ))

    # 5. Business Scenario
    story.append(Paragraph("4. Business Scenario (Mobile Wallet Application)", styles["SectionHead"]))
    story.append(Paragraph(
        "Under DS-505 Scenario 1 (Mobile Wallet App), the system monitors five channels (P2P_Transfer, "
        "Merchant_Payment, Bill_Payment, Mobile_Topup, Cash_Out) across Android, iOS, and Web_Wallet clients. "
        "Compulsory domain fraud patterns implemented are: (1) Velocity Burst (5 or more transfers within 10 minutes), "
        "(2) New-Device Login Flag (account access from an unrecognized device), and (3) Large Night-Time Transfers "
        "(22:00-05:59 high-value transfers >= 3x the user's 7-day average), alongside stealth daytime fraud and "
        "legitimate look-alike traffic so no single heuristic suffices.",
        styles["Body"],
    ))

    # 6. Dataset Generation & Original Dataset Audit
    story.append(Paragraph("5. Dataset Generation and Comparison with Original Dataset", styles["SectionHead"]))
    story.append(Paragraph(
        "Inspection of the initial file (synthetic_fraud_prepared_dataset.csv) revealed 50,000 rows and 26 columns "
        "with zero missing values or duplicates, but it failed DS-505 Mobile Wallet requirements: its fraud rate "
        "was 32.134% (16,067 fraud), velocity bursts >= 5 in 10 minutes had 0 occurrences, no new-device login "
        "column existed, night-time fraud showed no elevation (31.95% vs. 32.22% day), and Is_Weekend was "
        "inconsistent with Transaction_Weekday. Preserving the original file untouched, src/data_generator.py "
        "(seed=42) generates dataset/mobile_wallet_transactions.csv with 30,000 rows, 500 accounts, 21 columns, "
        "and exactly 600 fraud rows (2.00%).",
        styles["Body"],
    ))
    story.append(_styled_table([
        ["Criterion", "Original Dataset", "Generated Mobile Wallet Dataset"],
        ["Rows / Accounts", "50,000 / 8,963", "30,000 / 500 (~60 txns/account)"],
        ["Fraud Rate (Req: 1%-3%)", "32.134% (FAIL)", "2.00% (600 / 30,000) (PASS)"],
        ["Velocity Burst >=5 in 10m", "0 events (FAIL)", "68 fraud txns (txns_last_10min>=5) + 10 legit look-alikes"],
        ["New-Device Login Flag", "Absent (FAIL)", "is_new_device boolean (308 fraud, 1,015 legit)"],
        ["Large Night Transfer Pattern", "Absent (~32% flat) (FAIL)", "141 fraud vs 61 legit (is_night & ratio>=3.0)"],
        ["Weekend Consistency", "Inconsistent with weekday", "Exact match with timestamp.dayofweek >= 5"],
    ], [1.7 * inch, 2.2 * inch, 2.7 * inch], styles))
    story.append(Spacer(1, 0.1 * inch))

    # 7. Data Dictionary
    story.append(Paragraph("6. Complete Data Dictionary", styles["SectionHead"]))
    story.append(_styled_table([
        ["Column", "Type", "Description", "Example", "Role"],
        ["transaction_id", "String", "Unique transaction ID", "TXN_000001", "ID (dropped)"],
        ["account_id", "String", "Wallet account ID (WALLET_0001..0500)", "WALLET_0142", "ID (dropped)"],
        ["timestamp", "Timestamp", "Transaction timestamp", "2025-01-15 02:14:30", "Timestamp"],
        ["transaction_amount", "Float", "Transaction amount", "4520.50", "Numeric Feature"],
        ["account_balance", "Float", "Balance before transaction", "68400.00", "Numeric Feature"],
        ["transaction_type", "Categorical", "P2P_Transfer, Merchant_Payment, Bill_Payment, Mobile_Topup, Cash_Out", "P2P_Transfer", "Categorical"],
        ["device_type", "Categorical", "Android, iOS, Web_Wallet", "Android", "Categorical"],
        ["location", "Categorical", "6 Pakistani cities", "Multan", "Categorical"],
        ["merchant_category", "Categorical", "8 recipient/merchant categories", "Peer_Transfer", "Categorical"],
        ["authentication_method", "Categorical", "PIN, Biometric, OTP, Password", "Biometric", "Categorical"],
        ["is_new_device", "Boolean", "Unrecognized device login flag", "False", "Boolean Feature"],
        ["ip_risk_flag", "Boolean", "Suspicious/VPN IP flag", "False", "Boolean Feature"],
        ["is_night", "Boolean", "Hour in 22:00-05:59", "True", "Boolean Feature"],
        ["is_weekend", "Boolean", "Saturday or Sunday", "False", "Boolean Feature"],
        ["transaction_hour", "Integer", "Hour of day (0-23)", "2", "Numeric Feature"],
        ["txns_last_10min", "Integer", "Account txns in prior 10 min", "6", "Numeric Feature"],
        ["txns_last_24h", "Integer", "Account txns in prior 24 hours", "8", "Numeric Feature"],
        ["avg_amount_7d", "Float", "Trailing 7-day account avg amount", "3180.40", "Numeric Feature"],
        ["amount_to_avg_ratio", "Float", "transaction_amount / avg_amount_7d", "4.125", "Numeric Feature"],
        ["failed_logins_24h", "Integer", "Failed login attempts in 24h", "2", "Numeric Feature"],
        ["is_fraud", "Integer", "0 = Legitimate, 1 = Fraud", "0", "Target Label"],
    ], [1.35 * inch, 0.8 * inch, 2.25 * inch, 1.15 * inch, 1.05 * inch], styles))

    # 8. EDA
    story.append(Paragraph("7. Exploratory Data Analysis (EDA)", styles["SectionHead"]))
    story.append(Paragraph(
        "Automated EDA assertions confirmed zero missing values, zero duplicate IDs, non-negative balances, and "
        "exact timestamp consistency. Key risk differentiators in dataset/mobile_wallet_transactions.csv include "
        "Web_Wallet fraud rate (6.69% vs. 1.60% Android), Password/OTP auth fraud rates (7.81% / 5.04% vs. 0.47% "
        "Biometric), and top Pearson correlations with is_fraud: txns_last_10min (0.419), amount_to_avg_ratio (0.372), "
        "ip_risk_flag (0.369), is_new_device (0.326), and failed_logins_24h (0.306).",
        styles["Body"],
    ))
    _add_plot(story, PLOTS_WALLET / "01_fraud_distribution.png", "Figure 1: Mobile Wallet Class Distribution (29,400 Legitimate vs. 600 Fraud = 2.00%).", styles, 4.6, 2.7)
    _add_plot(story, PLOTS_WALLET / "05_transaction_hour.png", "Figure 2: Hourly Transaction Volume and Night-Time Fraud Rate Elevation.", styles, 5.8, 2.6)
    _add_plot(story, PLOTS_WALLET / "08_correlation_heatmap.png", "Figure 3: Numerical and Boolean Feature Correlation Heatmap.", styles, 5.5, 4.0)

    # 9 & 10. Preprocessing & Feature Engineering
    story.append(Paragraph("8. Data Preprocessing", styles["SectionHead"]))
    story.append(Paragraph(
        "To eliminate data leakage, src/preprocessing.py encapsulates row-level transformations inside a "
        "Scikit-learn ColumnTransformer within a Pipeline. Numeric features (14) use median SimpleImputer + "
        "StandardScaler; booleans (6) use most-frequent SimpleImputer; categoricals (5) use most-frequent "
        "SimpleImputer + OneHotEncoder(handle_unknown='ignore'), yielding 46 transformed features fitted "
        "exclusively on X_train. Both an 80/20 Stratified split (24,000 train / 6,000 test) and an 80/20 "
        "Chronological split (2025-01-01..2025-03-14 train / 2025-03-14..2025-03-31 test) were validated.",
        styles["Body"],
    ))

    story.append(Paragraph("9. Feature Engineering", styles["SectionHead"]))
    story.append(Paragraph(
        "Eight domain features are computed per row via FunctionTransformer(engineer_features) while dropping "
        "raw identifiers (transaction_id, account_id, timestamp): day_of_week, cyclical hour encodings "
        "(hour_sin, hour_cos), log_amount, log_balance, amount_to_balance_ratio, night_high_amount "
        "(is_night & amount_to_avg_ratio >= 3.0), and new_device_risk_ip (is_new_device & ip_risk_flag).",
        styles["Body"],
    ))

    # 11. Model Training
    story.append(Paragraph("10. Model Training", styles["SectionHead"]))
    story.append(Paragraph(
        "With fixed seed=42, five estimators were trained: Majority-Class DummyClassifier (baseline), Logistic "
        "Regression (compared unweighted vs. class_weight='balanced'), Decision Tree (class_weight='balanced', "
        "max_depth=8, min_samples_leaf=10), Random Forest (200 trees, max_depth=12, min_samples_leaf=5, "
        "class_weight='balanced_subsample'), and unsupervised Isolation Forest (200 trees, contamination=train_fraud_rate). "
        "All trained pipelines were serialized using joblib into models/.",
        styles["Body"],
    ))

    # 12. Evaluation Results
    story.append(Paragraph("11. Evaluation Results", styles["SectionHead"]))
    story.append(Paragraph(
        "Table below reports held-out Stratified 80/20 test performance (6,000 rows, 120 fraud). On Logistic "
        "Regression, enabling class_weight='balanced' increased recall from 0.7667 to 0.9167 while lowering default-0.50 "
        "precision from 0.9388 to 0.2973, demonstrating why threshold tuning is essential. Random Forest achieved the "
        "strongest balanced F1 (0.7848) with 0.8387 PR-AUC (and 0.8656 PR-AUC on the Chronological split).",
        styles["Body"],
    ))
    story.append(_styled_table([
        ["Model", "Precision", "Recall", "F1-Score", "PR-AUC", "Accuracy (Addtl.)", "TN / FP / FN / TP"],
        ["Baseline (Majority)", "0.0000", "0.0000", "0.0000", "0.0200", "0.9800", "5880 / 0 / 120 / 0"],
        ["Logistic Reg. (Balanced)", "0.2973", "0.9167", "0.4490", "0.8516", "0.9550", "5620 / 260 / 10 / 110"],
        ["Decision Tree (Balanced)", "0.3292", "0.8750", "0.4784", "0.6961", "0.9618", "5666 / 214 / 15 / 105"],
        ["Random Forest (Balanced)", "0.7949", "0.7750", "0.7848", "0.8387", "0.9915", "5856 / 24 / 27 / 93"],
        ["Isolation Forest", "0.6250", "0.6250", "0.6250", "0.6509", "0.9850", "5835 / 45 / 45 / 75"],
    ], [1.45 * inch, 0.75 * inch, 0.65 * inch, 0.75 * inch, 0.7 * inch, 0.95 * inch, 1.35 * inch], styles))
    story.append(Spacer(1, 0.1 * inch))
    _add_plot(story, PLOTS_WALLET / "11_precision_recall_curves.png", "Figure 4: Held-Out Precision-Recall Curves Across All Trained Models.", styles, 5.3, 3.2)
    _add_plot(story, PLOTS_WALLET / "12_confusion_matrices.png", "Figure 5: Confusion Matrices on Stratified 80/20 Held-Out Test Set.", styles, 5.4, 3.8)

    # 13. Business Rules
    story.append(Paragraph("12. Business Rules", styles["SectionHead"]))
    story.append(_styled_table([
        ["Rule ID", "Condition", "Action Hint", "False-Positive Risk"],
        ["R1_VELOCITY_BURST", "txns_last_10min >= 5", "BLOCK", "Low-Medium (rapid bill/top-up bursts)"],
        ["R2_NEW_DEVICE", "is_new_device == True", "REVIEW", "Medium (phone upgrade / Web Wallet)"],
        ["R3_LARGE_NIGHT_TXN", "is_night & amount_to_avg_ratio >= 3.0", "REVIEW", "Low-Medium (late-night travel/bills)"],
        ["R4_SUSPICIOUS_IP", "ip_risk_flag == True", "REVIEW", "Medium (legitimate VPN users)"],
        ["R5_MULTIPLE_FAILED_LOGINS", "failed_logins_24h >= 3", "REVIEW", "Low (occasional forgotten PIN)"],
        ["R6_UNUSUALLY_LARGE_AMOUNT", "ratio >= 4.0 or amt/balance >= 0.70", "REVIEW", "Medium (high-value legitimate spend)"],
    ], [1.65 * inch, 2.05 * inch, 0.85 * inch, 2.05 * inch], styles))

    # 14. Cost Analysis
    story.append(Paragraph("13. Cost Analysis", styles["SectionHead"]))
    story.append(Paragraph(
        "Using operational cost assumptions of 15,000 per missed fraud (FN), 350 per manual review, and 1,200 per "
        "false block, a probability threshold sweep across Random Forest predictions minimized binary cost at "
        "threshold = 0.20 (234,650 total cost, Recall 0.9083, Precision 0.3539 vs. 1,800,000 with no detection).",
        styles["Body"],
    ))
    _add_plot(story, PLOTS_WALLET / "13_cost_vs_threshold.png", "Figure 6: Total Fraud + Review Cost Across Decision Thresholds.", styles, 5.4, 2.8)

    # 15. Decision Engine
    story.append(Paragraph("14. Hybrid Decision Engine", styles["SectionHead"]))
    story.append(Paragraph(
        "Combining Random Forest probability p_fraud (review >= 0.20, block >= 0.75) with the six business rules "
        "produced 5,617 APPROVE (5,606 legit, 11 missed fraud), 288 REVIEW (262 legit, 26 fraud), and 95 BLOCK "
        "(12 legit, 83 fraud) on the 6,000-row held-out test set, achieving 90.83% fraud capture (109/120) at "
        "280,200 total cost (84.4% cost reduction vs. no detection). src/predict.py reproduces this exact "
        "pipeline and decision logic on any input CSV.",
        styles["Body"],
    ))

    # 16. Dashboard
    story.append(Paragraph("15. Streamlit Interactive Dashboard (Level 2 — Option A)", styles["SectionHead"]))
    story.append(Paragraph(
        "app.py provides a three-tab operational dashboard powered by the saved Random Forest pipeline and "
        "rules engine: (1) Summary KPIs (Total, Fraudulent, Legitimate, Fraud %) and interactive charts by hour, "
        "transaction type, device, and authentication method; (2) Single Transaction Prediction form displaying "
        "fraud probability, APPROVE/REVIEW/BLOCK decision, triggered rules, and human-readable explanation; and "
        "(3) Batch CSV upload with flagged transaction filtering and downloadable scored predictions. Headless "
        "server startup was verified via HTTP /_stcore/health returning 200 ok.",
        styles["Body"],
    ))

    # 17. Testing
    story.append(Paragraph("16. Automated Testing (Pytest Verification)", styles["SectionHead"]))
    story.append(_styled_table([
        ["Test Module / Case", "Verified Behaviour", "Actual Result"],
        ["test_data_generator.py (4 tests)", "Row >= 20k, accounts >= 100, 1-3% fraud, seed reproducibility, all 3 patterns, timestamp consistency", "4 PASSED"],
        ["test_preprocessing.py (3 tests)", "80/20 stratified & chronological split invariants, zero NaNs, train-only scaler fit, joblib round-trip", "3 PASSED"],
        ["test_predict_and_rules.py (6 tests)", "All 6 individual business rules, APPROVE/REVIEW/BLOCK transitions, training-prediction parity, missing-column error, cost accounting, dashboard single-row scoring", "6 PASSED"],
    ], [1.9 * inch, 3.6 * inch, 1.1 * inch], styles))

    # 18. Ethics & Limitations
    story.append(Paragraph("17. Ethics, Fairness, and Limitations", styles["SectionHead"]))
    story.append(Paragraph(
        "False positives (262 legitimate reviews and 12 legitimate blocks on 6,000 test transactions) create "
        "customer inconvenience and risk blocking urgent payments. Higher rule sensitivity on Web_Wallet or VPN "
        "users can disproportionately inconvenience privacy-conscious or desktop users, requiring clear appeal "
        "workflows (REVIEW before BLOCK). Key limitations: the dataset is synthetic rather than live production "
        "wallet traffic; the environment ran on Python 3.14.3 rather than Python 3.12; and validation on an "
        "instructor-approved public benchmark dataset remains to be added as the second experiment.",
        styles["Body"],
    ))

    # 19. AI Tool Usage Declaration
    story.append(Paragraph("18. Declaration of Generative AI Tool Usage", styles["SectionHead"]))
    story.append(Paragraph(
        "An AI coding assistant (Antigravity) was used to scaffold modular Python code, EDA notebooks, unit tests, "
        "the Streamlit dashboard, and the ReportLab PDF builder from student-supplied project specifications and "
        "prompts covering dataset inspection, EDA, preprocessing, model training, rule-based decision logic, "
        "and reporting. All outputs were executed locally, verified with pytest and nbconvert, and reviewed by "
        "the student, who assumes full responsibility for explaining every line submitted.",
        styles["Body"],
    ))

    # 20. Conclusion & References
    story.append(Paragraph("19. Conclusion and References", styles["SectionHead"]))
    story.append(Paragraph(
        "This project delivered a complete, reproducible DS-505 Mobile Wallet fraud detection pipeline replacing "
        "an unsuitable 32.134%-fraud dataset with a compliant 2.00%-fraud Mobile Wallet dataset, leak-free "
        "preprocessing, four evaluated models, six actionable business rules, cost-justified thresholds, a "
        "production CLI scorer, a Streamlit dashboard, and 13 passing automated tests.",
        styles["Body"],
    ))
    story.append(Paragraph("<b>References:</b>", styles["Body"]))
    for ref in [
        "1. DS-505 Data Mining Semester Project Specification, MNS University of Agriculture, Multan.",
        "2. Pedregosa et al., Scikit-learn: Machine Learning in Python (ColumnTransformer, Pipeline, RandomForestClassifier, IsolationForest), https://scikit-learn.org/.",
        "3. The Pandas Development Team, pandas documentation, https://pandas.pydata.org/.",
        "4. Streamlit Documentation, https://docs.streamlit.io/.",
        "5. Pytest Documentation, https://docs.pytest.org/.",
        "6. ReportLab PDF Library User Guide, https://www.reportlab.com/docs/reportlab-userguide.pdf.",
    ]:
        story.append(Paragraph(ref, styles["Body"]))

    doc.build(story)
    return OUTPUT_PDF


if __name__ == "__main__":
    out = build_report()
    print(f"Generated PDF report: {out} ({out.stat().st_size:,} bytes)")
