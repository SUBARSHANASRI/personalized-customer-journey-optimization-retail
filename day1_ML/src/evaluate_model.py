"""
Day 1 - ML Level
Generates evaluation artifacts for the best trained model:
 - Confusion matrix plot
 - ROC curve plot
 - Feature importance plot (permutation importance, model-agnostic)
"""
import os
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.inspection import permutation_importance

from data_preprocessing import load_and_preprocess

OUT_DIR = "../outputs"


def evaluate():
    X_train, X_test, y_train, y_test, feature_names, preprocessor = load_and_preprocess()
    bundle = joblib.load(f"{OUT_DIR}/model/best_model.joblib")
    model = bundle["model"]
    model_name = bundle["model_name"]

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Retained", "Churned"],
                yticklabels=["Retained", "Churned"])
    plt.title(f"Confusion Matrix - {model_name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/confusion_matrix.png", dpi=120)
    plt.close()

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, color="#DD8452", lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {model_name}")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/roc_curve.png", dpi=120)
    plt.close()

    # Feature importance (permutation-based, works for any model type)
    perm = permutation_importance(model, X_test, y_test, n_repeats=10,
                                   random_state=42, n_jobs=-1)
    importances = perm.importances_mean
    order = np.argsort(importances)[::-1][:15]
    plt.figure(figsize=(8, 6))
    plt.barh([feature_names[i] for i in order][::-1], importances[order][::-1],
              color="#55A868")
    plt.title(f"Top 15 Feature Importances (Permutation) - {model_name}")
    plt.xlabel("Mean Decrease in Score")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/feature_importance.png", dpi=120)
    plt.close()

    print(f"Saved confusion_matrix.png, roc_curve.png, feature_importance.png to {OUT_DIR}/")
    print("\nTop 10 most important features:")
    for i in order[:10]:
        print(f"  {feature_names[i]}: {importances[i]:.4f}")


if __name__ == "__main__":
    evaluate()
