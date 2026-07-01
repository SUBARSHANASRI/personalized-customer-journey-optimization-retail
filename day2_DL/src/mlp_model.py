"""
Day 2 - Deep Learning Level
A deep, multi-layer feed-forward neural network (MLP) trained on the same
tabular churn features used in Day 1, for direct apples-to-apples
comparison against the ML baseline.

Uses sklearn's MLPClassifier (a true multi-layer perceptron trained with
backpropagation and the Adam optimizer) with 3 hidden layers - i.e. an
actual deep architecture, not a linear model.
"""
import sys
import os

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DAY1_SRC = os.path.abspath(os.path.join(CURRENT_DIR, "..", "..", "day1_ML", "src"))

if DAY1_SRC not in sys.path:
    sys.path.insert(0, DAY1_SRC)
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)

from data_preprocessing import load_and_preprocess  # reused from Day 1


def train_mlp():
    # Reuse Day 1's exact preprocessing pipeline (imputation, encoding, scaling,
    # stratified split) so the DL model is evaluated on the same feature space.
    DATA_PATH = os.path.abspath(
        os.path.join(CURRENT_DIR, "..", "..", "day1_ML", "data", "customer_churn_data.csv")
    )

    X_train, X_test, y_train, y_test, feature_names, preprocessor = load_and_preprocess(
        path=DATA_PATH
    )
    # MLPClassifier has no built-in class_weight support, so we balance the
    # training set via random oversampling of the minority (churn) class.
    rng = np.random.default_rng(42)
    minority_idx = np.where(y_train == 1)[0]
    majority_idx = np.where(y_train == 0)[0]
    oversampled_minority = rng.choice(minority_idx, size=len(majority_idx), replace=True)
    balanced_idx = np.concatenate([majority_idx, oversampled_minority])
    rng.shuffle(balanced_idx)
    X_train, y_train = X_train[balanced_idx], y_train[balanced_idx]

    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32, 16),
        activation="relu",
        solver="adam",
        alpha=5e-3,
        learning_rate_init=1e-3,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
        random_state=42,
    )
    mlp.fit(X_train, y_train)

    y_pred = mlp.predict(X_test)
    y_proba = mlp.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1_score": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "n_layers": len(mlp.hidden_layer_sizes) + 1,
        "n_training_iterations": mlp.n_iter_,
    }
    return mlp, metrics, mlp.loss_curve_, (X_test, y_test, y_proba)


if __name__ == "__main__":
    mlp, metrics, loss_curve, _ = train_mlp()
    print("Deep MLP metrics:", metrics)
