"""
Day 3 - NLP Level
Sentiment analysis / text classification on customer reviews.
Compares TF-IDF + Logistic Regression vs TF-IDF + Multinomial Naive Bayes.
"""
import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
)

from text_preprocessing import preprocess_corpus

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(CURRENT_DIR, "..", "data", "customer_reviews.csv")
OUT_DIR = os.path.join(CURRENT_DIR, "..", "outputs")

os.makedirs(os.path.join(OUT_DIR, "model"), exist_ok=True)

def plot_confusion_matrix(cm, labels, model_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=labels, yticklabels=labels)
    plt.title(f"Confusion Matrix - {model_name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/confusion_matrix.png", dpi=120)
    plt.close()


def load_data():
    df = pd.read_csv(DATA_PATH)
    df["processed_text"] = preprocess_corpus(df["review_text"].tolist())
    return df


def train_and_evaluate():
    df = load_data()
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["processed_text"], df["sentiment"], test_size=0.2,
        random_state=42, stratify=df["sentiment"]
    )

    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=2)
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
        "multinomial_nb": MultinomialNB(),
    }

    results = {}
    fitted = {}
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        metrics = {
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "precision_macro": round(precision_score(y_test, y_pred, average="macro"), 4),
            "recall_macro": round(recall_score(y_test, y_pred, average="macro"), 4),
            "f1_macro": round(f1_score(y_test, y_pred, average="macro"), 4),
        }
        results[name] = metrics
        fitted[name] = clf
        print(f"[{name}] " + " | ".join(f"{k}={v}" for k, v in metrics.items()))

    best_name = max(results, key=lambda n: results[n]["f1_macro"])
    best_model = fitted[best_name]
    y_pred_best = best_model.predict(X_test)

    report = classification_report(y_test, y_pred_best, output_dict=True)
    cm = confusion_matrix(y_test, y_pred_best, labels=sorted(df["sentiment"].unique()))

    joblib.dump(
    {"model": best_model, "vectorizer": vectorizer, "model_name": best_name},
    os.path.join(OUT_DIR, "model", "sentiment_model.joblib")
)
    with open(os.path.join(OUT_DIR, "classification_report.json"), "w") as f:

        json.dump({"model_comparison": results, "best_model": best_name,
                    "detailed_report": report}, f, indent=2)

    print(f"\nBest model: {best_name}")
    return results, best_name, cm, (X_test, y_test, y_pred_best, vectorizer, best_model)


if __name__ == "__main__":
    results, best_name, cm, extra = train_and_evaluate()
    labels = sorted(load_data()["sentiment"].unique())
    plot_confusion_matrix(cm, labels, best_name)
    print(f"Saved confusion_matrix.png to {OUT_DIR}/")
