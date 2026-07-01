"""
Day 3 - NLP Level
Named Entity Recognition (NER) for the retail review domain.

Uses a gazetteer (dictionary) + regex-based approach rather than a
pretrained NER model (no internet access to download spaCy/BERT NER
weights in this environment). This is a legitimate, widely-used NER
strategy for narrow, well-defined domains such as e-commerce product
reviews, where the entity vocabulary (products, features, brands) is
largely closed-set.

Entity types extracted:
 - PRODUCT : e.g. "blender", "smartwatch", "running shoes"
 - FEATURE : e.g. "battery life", "build quality", "customer support"
 - ORG     : company / support-related mentions ("customer support", "warranty")
 - MONEY   : any dollar amounts mentioned (regex)
"""
import re
import json
import pandas as pd
import os

PRODUCTS = ["backpack", "smartwatch", "blender", "running shoes", "headphones",
            "office chair", "laptop stand", "coffee maker", "yoga mat", "camera"]
FEATURES = ["battery life", "build quality", "customer support", "packaging",
            "user interface", "warranty", "return policy", "material quality",
            "sound quality", "comfort"]

MONEY_PATTERN = re.compile(r"\$\s?\d+(?:\.\d{1,2})?")


def extract_entities(text: str):
    text_lower = text.lower()
    entities = []

    for product in PRODUCTS:
        for m in re.finditer(re.escape(product), text_lower):
            entities.append({"text": text[m.start():m.end()], "label": "PRODUCT",
                              "start": m.start(), "end": m.end()})

    for feature in FEATURES:
        for m in re.finditer(re.escape(feature), text_lower):
            entities.append({"text": text[m.start():m.end()], "label": "FEATURE",
                              "start": m.start(), "end": m.end()})

    for m in MONEY_PATTERN.finditer(text):
        entities.append({"text": m.group(), "label": "MONEY",
                          "start": m.start(), "end": m.end()})

    entities.sort(key=lambda e: e["start"])
    return entities


def run_ner_on_corpus(n_samples=15):
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(CURRENT_DIR, "..", "data", "customer_reviews.csv")
    df = pd.read_csv(csv_path)
    sample = df.sample(n=n_samples, random_state=42)

    results = []
    for _, row in sample.iterrows():
        ents = extract_entities(row["review_text"])
        results.append({
            "review_text": row["review_text"],
            "sentiment": row["sentiment"],
            "entities": ents,
        })

    # Corpus-wide entity frequency
    all_ents = []
    for _, row in df.iterrows():
        all_ents.extend(extract_entities(row["review_text"]))
    ent_df = pd.DataFrame(all_ents)
    freq_by_label = ent_df.groupby(["label", "text"]).size().reset_index(name="count") \
        if not ent_df.empty else pd.DataFrame()

    return results, freq_by_label


if __name__ == "__main__":
    results, freq_by_label = run_ner_on_corpus()

    print("Sample NER outputs:\n")
    for r in results[:5]:
        print("Text:", r["review_text"])
        print("Entities:", r["entities"])
        print()

    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    OUTPUT_DIR = os.path.join(CURRENT_DIR, "..", "outputs")

    with open(os.path.join(OUTPUT_DIR, "sample_ner_output.json"), "w") as f:
        json.dump(results, f, indent=2)

    top_products = freq_by_label[freq_by_label["label"] == "PRODUCT"] \
        .sort_values("count", ascending=False).head(10)
    top_features = freq_by_label[freq_by_label["label"] == "FEATURE"] \
        .sort_values("count", ascending=False).head(10)

    print("Top mentioned products:\n", top_products.to_string(index=False))
    print("\nTop mentioned features:\n", top_features.to_string(index=False))

    freq_by_label.to_csv(
        os.path.join(OUTPUT_DIR, "entity_frequency.csv"),
        index=False
    )

    print("\nSaved sample_ner_output.json and entity_frequency.csv to outputs/")