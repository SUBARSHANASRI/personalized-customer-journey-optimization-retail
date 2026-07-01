"""
Day 1 - ML Level
Trains and compares several baseline ML classifiers for churn prediction:
 - Logistic Regression
 - Random Forest
 - Gradient Boosting
 - Support Vector Machine (RBF kernel)

The best model (by ROC-AUC on the held-out test set) is saved to
../outputs/model/best_model.joblib together with the fitted preprocessor.
"""
import os
import json
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)

from data_preprocessing import load_and_preprocess

OUT_DIR = "../outputs"
MODEL_DIR = f"{OUT_DIR}/model"
os.makedirs(MODEL_DIR, exist_ok=True)

MODELS = {
    "logistic_regression": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42),
    "random_forest": RandomForestClassifier(
        n_estimators=300, max_depth=10, class_weight="balanced",
        random_state=42, n_jobs=-1),
    "gradient_boosting": GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42),
    "svm_rbf": SVC(
        kernel="rbf", C=1.0, probability=True, class_weight="balanced",
        random_state=42),
}


def train_and_evaluate_all():
    X_train, X_test, y_train, y_test, feature_names, preprocessor = load_and_preprocess()

    results = {}
    fitted_models = {}

    for name, model in MODELS.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "precision": round(precision_score(y_test, y_pred), 4),
            "recall": round(recall_score(y_test, y_pred), 4),
            "f1_score": round(f1_score(y_test, y_pred), 4),
            "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        }
        results[name] = metrics
        fitted_models[name] = model
        print(f"[{name}] " + " | ".join(f"{k}={v}" for k, v in metrics.items()))

    best_name = max(results, key=lambda n: results[n]["roc_auc"])
    best_model = fitted_models[best_name]
    print(f"\nBest model by ROC-AUC: {best_name}")

    joblib.dump(
        {"model": best_model, "preprocessor": preprocessor,
         "feature_names": feature_names, "model_name": best_name},
        f"{MODEL_DIR}/best_model.joblib",
    )

    with open(f"{OUT_DIR}/metrics.json", "w") as f:
        json.dump({"results": results, "best_model": best_name}, f, indent=2)

    return results, best_name, fitted_models, (X_train, X_test, y_train, y_test, feature_names)


if __name__ == "__main__":
    train_and_evaluate_all()
