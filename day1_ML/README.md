# Day 1 — Machine Learning (ML) Level
## Personalized Customer Journey Optimization for Retail

This module implements the **foundational ML baseline** for the retail
customer-journey project: a **churn prediction** model built on aggregated,
tabular customer behavior data (sessions, purchases, engagement, support
tickets, etc.).

This is a self-contained, independently runnable project. Day 2 (Deep
Learning) builds on top of the same underlying customer dataset and uses
this ML result as its comparison baseline.

---

## 1. Problem Statement

Predict whether a customer will **churn** (`churn = 1`) based on their
historical behavior across the retail touchpoints (website/app sessions,
purchase history, engagement, and support interactions), so the business
can proactively intervene with retention offers or personalized journeys.

## 2. Folder Structure

```
day1_ML/
├── data/
│   └── customer_churn_data.csv          # 6,000 customers, 19 raw columns
├── src/
│   ├── data_preprocessing.py            # cleaning, imputation, encoding, scaling, split
│   ├── feature_engineering.py           # 5 derived features + written report
│   ├── eda.py                           # exploratory data analysis + 6 plots
│   ├── train_model.py                   # trains & compares 4 ML models
│   ├── evaluate_model.py                # confusion matrix, ROC curve, feature importance
│   └── run_all.py                       # orchestrates the full pipeline end-to-end
├── outputs/
│   ├── eda_plots/                       # 6 EDA charts (.png)
│   ├── model/best_model.joblib          # best fitted model + preprocessor bundle
│   ├── feature_engineering_report.txt
│   ├── metrics.json                     # metrics for all 4 models
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── feature_importance.png
├── requirements.txt
└── README.md
```

## 3. Dataset

Synthetically generated (`_shared/generate_data.py`, seed = 42) but built
with realistic, non-trivial statistical relationships between features and
the churn label so that the models have genuine signal to learn from.

| Property | Value |
|---|---|
| Rows (customers) | 6,000 |
| Raw columns | 19 |
| Churn rate | 19.2% (realistic class imbalance) |
| Missing values | Intentionally injected (~3%) in `age`, `avg_session_duration_min`, `email_open_rate`, `region`, `device_type` to exercise the cleaning pipeline |

**Key raw features:** `age`, `region`, `device_type`, `acquisition_channel`,
`loyalty_tier`, `tenure_days`, `sessions_last_30d`,
`avg_session_duration_min`, `pages_viewed_per_session`,
`cart_abandon_rate`, `total_purchases_last_year`,
`total_spend_last_year`, `days_since_last_purchase`, `email_open_rate`,
`support_tickets_last_year`, `discount_usage_rate`, `wishlist_items`.

## 4. How to Run

```bash
cd day1_ML/src
pip install -r ../requirements.txt   # if not already installed
python3 run_all.py
```

This runs, in order: EDA → feature engineering → model training/comparison
→ evaluation. Each step can also be run individually
(`python3 eda.py`, `python3 train_model.py`, etc.) — every script uses
relative paths from `src/`.

## 5. Data Preprocessing

- **Missing values:** median imputation for numeric columns, most-frequent
  imputation for categorical columns (see `data_preprocessing.py`).
- **Encoding:** One-Hot Encoding for `region`, `device_type`,
  `acquisition_channel`, `loyalty_tier` (`handle_unknown="ignore"` for
  robustness to unseen categories).
- **Scaling:** `StandardScaler` on all numeric features.
- **Split:** 80/20 train/test, stratified on `churn` to preserve class
  balance (train churn rate 19.2%, test churn rate 19.3%).

## 6. Feature Engineering

Five engineered features are added on top of the raw columns (full
rationale in `outputs/feature_engineering_report.txt`):

1. `avg_spend_per_purchase` — spend normalized by purchase count
2. `engagement_score` — sessions × average session duration
3. `is_inactive_60d` — binary recency risk flag
4. `purchase_frequency` — purchases normalized by tenure
5. `ticket_to_purchase_ratio` — dissatisfaction proxy

After encoding, the final feature matrix has **36 features** feeding the
models.

## 7. Models Trained

| Model | Notes |
|---|---|
| Logistic Regression | `class_weight="balanced"`, linear baseline |
| Random Forest | 300 trees, max_depth=10, `class_weight="balanced"` |
| Gradient Boosting | 200 estimators, max_depth=3, lr=0.05 |
| SVM (RBF kernel) | `class_weight="balanced"`, probability outputs enabled |

## 8. Results (held-out test set, n=1,200)

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** ⭐ | 0.6525 | 0.2969 | 0.5887 | 0.3948 | **0.6864** |
| Random Forest | 0.7567 | 0.3607 | 0.3420 | 0.3511 | 0.6780 |
| Gradient Boosting | 0.8025 | 0.4318 | 0.0823 | 0.1382 | 0.6822 |
| SVM (RBF) | 0.6583 | 0.2923 | 0.5455 | 0.3807 | 0.6605 |

⭐ **Logistic Regression** is selected as the best model (highest ROC-AUC,
saved to `outputs/model/best_model.joblib`) since ROC-AUC is threshold-
independent and most robust under class imbalance. Note the classic
precision/recall trade-off: Gradient Boosting has the highest raw accuracy
but a very low recall (misses most actual churners), which is undesirable
for a retention use case where catching churners matters more than overall
accuracy.

Full metrics are saved to `outputs/metrics.json`.

## 9. Top Predictive Features (Permutation Importance)

1. `days_since_last_purchase` — dominant signal
2. `email_open_rate`
3. `engagement_score`
4. `is_inactive_60d`
5. `cart_abandon_rate`

This confirms the intuitive retail signal: **recency of purchase and
engagement dominate churn risk**, ahead of demographic or acquisition-
channel features.

## 10. Common Mistakes Avoided

- **Data leakage:** train/test split performed *before* fitting the
  preprocessor; `fit_transform` only on train, `transform` on test.
- **Class imbalance:** `class_weight="balanced"` used and ROC-AUC/F1
  reported alongside accuracy (which is misleading at 19% churn rate).
- **Overfitting:** tree-based models depth-capped; performance compared on
  a held-out test set only.
- **Scale sensitivity:** StandardScaler applied so Logistic Regression/SVM
  aren't dominated by high-magnitude features like `total_spend_last_year`.

## 11. Evaluation Rubric Mapping

| Criteria | Weight | Where addressed |
|---|---|---|
| Problem Understanding | 15% | Section 1 |
| Data Preprocessing | 20% | `data_preprocessing.py`, Section 5 |
| Model Selection & Training | 25% | `train_model.py`, Section 7 |
| Evaluation & Interpretation | 20% | `evaluate_model.py`, Sections 8–9 |
| Documentation | 20% | This README + `feature_engineering_report.txt` |
