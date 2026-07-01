# Day 2 - DL vs Day 1 - ML Comparison Report

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| ML Baseline (Logistic Regression) | 0.6525 | 0.2969 | 0.5887 | 0.3948 | 0.6864 |
| Deep MLP (tabular) | 0.7225 | 0.2548 | 0.2294 | 0.2415 | 0.6074 |
| RNN (sequential) | 0.985 | 0.9455 | 0.9838 | 0.9643 | 0.998 |

## Interpretation

- **ML baseline vs Deep MLP (same tabular features):** the ML baseline (logistic regression) reaches ROC-AUC=0.6864, while the Deep MLP reaches ROC-AUC=0.6074. On this dataset size (6,000 customers, 36 engineered features) and largely linear signal, additional network depth did not translate into better generalization than a well-regularized linear model - a realistic finding, not every problem benefits from deeper architectures, especially with limited tabular data.
- **RNN (sequential) vs both tabular models:** the RNN reaches ROC-AUC=0.998, far higher than either tabular model. This demonstrates the core Phase-1 upgrade thesis: modeling the *raw sequence* of a customer's last 10 sessions captures the declining-engagement trend that precedes churn far more directly than aggregated tabular summary statistics can.
- **Practical implication:** in production, session-level sequence models (RNN/LSTM/Transformer) should be prioritized wherever raw event-level data is available, while the tabular ML baseline remains valuable as a fast, interpretable fallback when only aggregated features exist.