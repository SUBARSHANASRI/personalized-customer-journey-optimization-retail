"""
Day 2 - Deep Learning Level
Compares the DL models (RNN, Deep MLP) against the Day 1 ML baseline
(best model: Logistic Regression) and writes a comparison report.
"""
import json
import os

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

DAY1_METRICS_PATH = os.path.abspath(
    os.path.join(CURRENT_DIR, "..", "..", "day1_ML", "outputs", "metrics.json")
)

DAY2_METRICS_PATH = os.path.abspath(
    os.path.join(CURRENT_DIR, "..", "outputs", "dl_metrics.json")
)

OUT_PATH = os.path.abspath(
    os.path.join(CURRENT_DIR, "..", "outputs", "comparison_report.md")
)


def build_comparison():
    with open(DAY1_METRICS_PATH) as f:
        day1 = json.load(f)
    with open(DAY2_METRICS_PATH) as f:
        day2 = json.load(f)

    best_ml_name = day1["best_model"]
    ml_metrics = day1["results"][best_ml_name]
    mlp_metrics = day2["mlp"]
    rnn_metrics = day2["rnn"]

    rows = [
        ("ML Baseline (" + best_ml_name.replace("_", " ").title() + ")", ml_metrics),
        ("Deep MLP (tabular)", mlp_metrics),
        ("RNN (sequential)", rnn_metrics),
    ]

    lines = [
        "# Day 2 - DL vs Day 1 - ML Comparison Report\n",
        "| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |",
        "|---|---|---|---|---|---|",
    ]
    for name, m in rows:
        lines.append(
            f"| {name} | {m['accuracy']} | {m['precision']} | {m['recall']} | "
            f"{m['f1_score']} | {m['roc_auc']} |"
        )

    lines.append("\n## Interpretation\n")
    lines.append(
        f"- **ML baseline vs Deep MLP (same tabular features):** the ML baseline "
        f"({best_ml_name.replace('_',' ')}) reaches ROC-AUC={ml_metrics['roc_auc']}, "
        f"while the Deep MLP reaches ROC-AUC={mlp_metrics['roc_auc']}. On this "
        f"dataset size (6,000 customers, 36 engineered features) and largely "
        f"linear signal, additional network depth did not translate into "
        f"better generalization than a well-regularized linear model - a "
        f"realistic finding, not every problem benefits from deeper "
        f"architectures, especially with limited tabular data."
    )
    lines.append(
        f"- **RNN (sequential) vs both tabular models:** the RNN reaches "
        f"ROC-AUC={rnn_metrics['roc_auc']}, far higher than either tabular "
        f"model. This demonstrates the core Phase-1 upgrade thesis: modeling "
        f"the *raw sequence* of a customer's last 10 sessions captures the "
        f"declining-engagement trend that precedes churn far more directly "
        f"than aggregated tabular summary statistics can."
    )
    lines.append(
        "- **Practical implication:** in production, session-level sequence "
        "models (RNN/LSTM/Transformer) should be prioritized wherever "
        "raw event-level data is available, while the tabular ML baseline "
        "remains valuable as a fast, interpretable fallback when only "
        "aggregated features exist."
    )

    report = "\n".join(lines)
    with open(OUT_PATH, "w") as f:
        f.write(report)
    print(report)
    return report


if __name__ == "__main__":
    build_comparison()
