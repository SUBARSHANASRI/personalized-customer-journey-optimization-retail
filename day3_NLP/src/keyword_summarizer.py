"""
Day 3 - NLP Level
Keyword extraction and lightweight extractive summarization.

- Per-review keyword extraction: top TF-IDF terms in each review.
- Per-sentiment-class keyword extraction: what words most distinguish
  positive vs negative vs neutral reviews (useful for the "pain points /
  emerging needs" goal in Phase 2 of the overall problem statement).
- Corpus-level "themed" summary: for each product, an extractive one-line
  digest built from a review mentioning it.
"""
import json
import re
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer

from text_preprocessing import preprocess_corpus

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(CURRENT_DIR, "..", "data", "customer_reviews.csv")
OUT_DIR = os.path.join(CURRENT_DIR, "..", "outputs")

PRODUCTS = ["backpack", "smartwatch", "blender", "running shoes", "headphones",
            "office chair", "laptop stand", "coffee maker", "yoga mat", "camera"]


def extract_keywords_per_review(df, top_k=5):
    processed = preprocess_corpus(df["review_text"].tolist())
    vectorizer = TfidfVectorizer(max_features=2000)
    tfidf_matrix = vectorizer.fit_transform(processed)
    terms = np.array(vectorizer.get_feature_names_out())

    keywords_list = []
    for row in tfidf_matrix:
        row = row.toarray().ravel()
        top_idx = row.argsort()[::-1][:top_k]
        top_idx = [i for i in top_idx if row[i] > 0]
        keywords_list.append(terms[top_idx].tolist())
    return keywords_list, vectorizer, tfidf_matrix, terms


def extract_keywords_per_class(df, top_k=15):
    class_keywords = {}
    for sentiment in df["sentiment"].unique():
        subset = df[df["sentiment"] == sentiment]["review_text"].tolist()
        processed = preprocess_corpus(subset)
        vectorizer = TfidfVectorizer(max_features=500)
        tfidf_matrix = vectorizer.fit_transform(processed)
        terms = np.array(vectorizer.get_feature_names_out())
        mean_scores = np.asarray(tfidf_matrix.mean(axis=0)).ravel()
        top_idx = mean_scores.argsort()[::-1][:top_k]
        class_keywords[sentiment] = list(zip(terms[top_idx].tolist(),
                                              mean_scores[top_idx].round(4).tolist()))
    return class_keywords


def build_product_summaries(df):
    """For each product, extract a representative positive review and a
    representative negative review as a compact extractive 'summary' of
    what customers like/dislike about it."""
    summaries = {}
    for product in PRODUCTS:
        mask = df["review_text"].str.lower().str.contains(re.escape(product))
        product_df = df[mask]
        if product_df.empty:
            continue

        pos_reviews = product_df[product_df["sentiment"] == "positive"]["review_text"]
        neg_reviews = product_df[product_df["sentiment"] == "negative"]["review_text"]

        # Prefer single-clause reviews (no "However," mixed-sentiment clause)
        # for a cleaner, more representative highlight.
        pos_clean = pos_reviews[~pos_reviews.str.contains("However")]
        neg_clean = neg_reviews[~neg_reviews.str.contains("However")]
        pos_pick = pos_clean if len(pos_clean) else pos_reviews
        neg_pick = neg_clean if len(neg_clean) else neg_reviews

        summaries[product] = {
            "n_mentions": int(mask.sum()),
            "positive_highlight": pos_pick.iloc[0] if len(pos_pick) else None,
            "negative_highlight": neg_pick.iloc[0] if len(neg_pick) else None,
            "sentiment_breakdown": product_df["sentiment"].value_counts().to_dict(),
        }
    return summaries


def plot_top_keywords(class_keywords):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    colors = {"positive": "#55A868", "negative": "#C44E52", "neutral": "#4C72B0"}
    for ax, sentiment in zip(axes, ["positive", "negative", "neutral"]):
        kws = class_keywords[sentiment][:10]
        words = [w for w, s in kws][::-1]
        scores = [s for w, s in kws][::-1]
        ax.barh(words, scores, color=colors[sentiment])
        ax.set_title(f"Top keywords - {sentiment}")
        ax.set_xlabel("Mean TF-IDF score")
    plt.tight_layout()
    plt.savefig(
    os.path.join(OUT_DIR, "top_keywords_by_sentiment.png"),
    dpi=120
)
    plt.close()


if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)

    keywords_list, vectorizer, tfidf_matrix, terms = extract_keywords_per_review(df, top_k=5)
    df_sample = df.copy()
    df_sample["top_keywords"] = keywords_list
    df_sample.head(20)[["review_text", "sentiment", "top_keywords"]].to_json(
    os.path.join(OUT_DIR, "sample_review_keywords.json"),
    orient="records",
    indent=2
)

    class_keywords = extract_keywords_per_class(df, top_k=15)
    with open(os.path.join(OUT_DIR, "keywords_by_sentiment.json"), "w") as f:
        json.dump(class_keywords, f, indent=2)
    plot_top_keywords(class_keywords)

    product_summaries = build_product_summaries(df)
    with open(os.path.join(OUT_DIR, "product_summaries.json"), "w") as f:
        json.dump(product_summaries, f, indent=2)

    print("Saved sample_review_keywords.json, keywords_by_sentiment.json,")
    print("top_keywords_by_sentiment.png, product_summaries.json to", OUT_DIR)

    print("\nExample - top keywords for POSITIVE reviews:")
    for w, s in class_keywords["positive"][:8]:
        print(f"  {w}: {s}")
    print("\nExample - top keywords for NEGATIVE reviews:")
    for w, s in class_keywords["negative"][:8]:
        print(f"  {w}: {s}")

    print("\nExample product summary ('headphones'):")
    print(json.dumps(product_summaries.get("headphones", {}), indent=2))
