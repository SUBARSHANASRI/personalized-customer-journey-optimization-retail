"""
Day 2 - Deep Learning Level
Trains both DL models:
 1. NumpyRNNClassifier on sequential per-session data (captures temporal
    engagement trends across a customer's last 10 sessions).
 2. Deep MLP (sklearn) on the same tabular features as Day 1's ML baseline.

Saves training curves, fitted artifacts, and metrics to ..outputs/
.
"""
import os
import json
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from numpy_rnn import NumpyRNNClassifier
from mlp_model import train_mlp
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)

OUT_DIR = "../outputs"
os.makedirs(f"{OUT_DIR}/model", exist_ok=True)


def train_rnn():
    d = np.load("data/customer_sequential_data.npz")
    X, y = d["X"], d["y"].astype(float)

    # Normalize per-feature using train-set statistics only
    n = len(X)
    n_train = int(n * 0.8)
    rng = np.random.default_rng(7)
    idx = rng.permutation(n)
    train_idx, test_idx = idx[:n_train], idx[n_train:]

    mean = X[train_idx].reshape(-1, X.shape[-1]).mean(axis=0)
    std = X[train_idx].reshape(-1, X.shape[-1]).std(axis=0) + 1e-8
    Xn = (X - mean) / std

    X_train, X_test = Xn[train_idx], Xn[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    model = NumpyRNNClassifier(n_features=X.shape[-1], hidden_size=24, seed=42)
    history = model.fit(X_train, y_train, epochs=40, batch_size=64, lr=0.02,
                         X_val=X_test, y_val=y_test)

    y_proba = model.predict_proba(X_test)
    y_pred = (y_proba > 0.5).astype(int)
    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1_score": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    }

    # Training curves
    plt.figure(figsize=(6, 4))
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Binary Cross-Entropy Loss")
    plt.title("RNN Training Curve - Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/rnn_loss_curve.png", dpi=120)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.plot(history["train_acc"], label="Train Acc")
    plt.plot(history["val_acc"], label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("RNN Training Curve - Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/rnn_accuracy_curve.png", dpi=120)
    plt.close()

    joblib.dump({"model": model, "mean": mean, "std": std}, f"{OUT_DIR}/model/rnn_model.joblib")

    return metrics, (X_test, y_test, y_proba)


def train_mlp_and_save():
    mlp, metrics, loss_curve, test_data = train_mlp()

    plt.figure(figsize=(6, 4))
    plt.plot(loss_curve)
    plt.xlabel("Training Iteration")
    plt.ylabel("Loss")
    plt.title("Deep MLP Training Curve - Loss")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/mlp_loss_curve.png", dpi=120)
    plt.close()

    joblib.dump(mlp, f"{OUT_DIR}/model/mlp_model.joblib")
    return metrics, test_data


if __name__ == "__main__":
    print("=" * 70)
    print("Training RNN on sequential session data...")
    print("=" * 70)
    rnn_metrics, rnn_test_data = train_rnn()
    print("RNN metrics:", rnn_metrics)

    print("\n" + "=" * 70)
    print("Training Deep MLP on tabular data...")
    print("=" * 70)
    mlp_metrics, mlp_test_data = train_mlp_and_save()
    print("MLP metrics:", mlp_metrics)

    with open(f"{OUT_DIR}/dl_metrics.json", "w") as f:
        json.dump({"rnn": rnn_metrics, "mlp": mlp_metrics}, f, indent=2)
    print(f"\nSaved metrics to {OUT_DIR}/dl_metrics.json")
