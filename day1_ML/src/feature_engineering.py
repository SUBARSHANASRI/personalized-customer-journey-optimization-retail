"""
Day 1 - ML Level
Feature engineering: derives additional signal-bearing features from the
raw customer table before the preprocessing pipeline runs.
"""
import pandas as pd
import numpy as np
import os


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Spend per purchase (avoids div-by-zero)
    df["avg_spend_per_purchase"] = df["total_spend_last_year"] / \
        df["total_purchases_last_year"].replace(0, np.nan)
    df["avg_spend_per_purchase"] = df["avg_spend_per_purchase"].fillna(0)

    # Engagement score: sessions weighted by average duration and pages
    df["engagement_score"] = (
        df["sessions_last_30d"] * df["avg_session_duration_min"].fillna(
            df["avg_session_duration_min"].median())
    )

    # Recency bucket: is the customer "at risk" based on inactivity
    df["is_inactive_60d"] = (df["days_since_last_purchase"] > 60).astype(int)

    # Purchase frequency relative to tenure (purchases per 100 days of tenure)
    df["purchase_frequency"] = (
        df["total_purchases_last_year"] / df["tenure_days"].clip(lower=1) * 100
    )

    # Support-ticket to purchase ratio - proxy for dissatisfaction
    df["ticket_to_purchase_ratio"] = (
        df["support_tickets_last_year"] /
        (df["total_purchases_last_year"] + 1)
    )

    return df


FEATURE_ENGINEERING_REPORT = """\
Feature Engineering Report - Day 1 (ML Level)
==============================================

New engineered features derived from raw customer behavior data:

1. avg_spend_per_purchase
   = total_spend_last_year / total_purchases_last_year
   Rationale: normalizes spend by purchase count, separating "big spenders per
   order" from "frequent small-basket" customers - a distinction raw spend
   alone cannot capture.

2. engagement_score
   = sessions_last_30d * avg_session_duration_min
   Rationale: a single scalar proxy for overall site engagement, combining
   visit frequency and visit depth.

3. is_inactive_60d
   = 1 if days_since_last_purchase > 60 else 0
   Rationale: converts a continuous recency signal into a binary "at risk"
   flag aligned with typical retail re-engagement windows.

4. purchase_frequency
   = (total_purchases_last_year / tenure_days) * 100
   Rationale: normalizes purchase count by customer tenure so that new and
   long-standing customers are compared fairly.

5. ticket_to_purchase_ratio
   = support_tickets_last_year / (total_purchases_last_year + 1)
   Rationale: proxy for dissatisfaction relative to purchase activity;
   customers who file many tickets relative to how much they buy are more
   likely to be at risk.

Missing-value handling:
- Numeric features: median imputation (robust to outliers such as
  total_spend_last_year).
- Categorical features: most-frequent-category imputation.

Scaling:
- All numeric features are standardized (zero mean, unit variance) via
  StandardScaler so that models sensitive to feature magnitude (e.g.
  Logistic Regression, SVM) are not biased toward large-scale features
  such as total_spend_last_year or tenure_days.

Encoding:
- Categorical features (region, device_type, acquisition_channel,
  loyalty_tier) are one-hot encoded with unknown-category handling enabled
  for robustness against unseen categories at inference time.
"""

if __name__ == "__main__":
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

    DATA_PATH = os.path.join(
        CURRENT_DIR, "..", "data", "customer_churn_data.csv"
    )

    OUTPUT_DIR = os.path.join(CURRENT_DIR, "..", "outputs")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    df_eng = engineer_features(df)

    new_cols = [c for c in df_eng.columns if c not in df.columns]

    print("New engineered columns:", new_cols)
    print(df_eng[new_cols].describe())

    report_path = os.path.join(
        OUTPUT_DIR,
        "feature_engineering_report.txt"
    )

    with open(report_path, "w") as f:
        f.write(FEATURE_ENGINEERING_REPORT)

    print(f"\nSaved feature engineering report to {report_path}")