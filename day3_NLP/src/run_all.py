"""
Day 3 - NLP Level
Runs the full NLP pipeline end-to-end: text preprocessing -> sentiment
classification -> NER extraction -> keyword extraction & summarization.

Usage (from day3_NLP/src):
    python3 run_all.py
"""
import subprocess
import sys

STEPS = [
    ("Text Preprocessing", "text_preprocessing.py"),
    ("Sentiment Classification", "sentiment_classifier.py"),
    ("Named Entity Recognition", "ner_extractor.py"),
    ("Keyword Extraction & Summarization", "keyword_summarizer.py"),
]


def main():
    for title, script in STEPS:
        print("\n" + "=" * 70)
        print(f"STEP: {title}")
        print("=" * 70)
        result = subprocess.run([sys.executable, f"src/{script}"])
        if result.returncode != 0:
            print(f"Step '{title}' failed. Aborting.")
            sys.exit(1)
    print("\nAll Day 3 (NLP) steps completed successfully.")
    print("Outputs available in: ../outputs/")


if __name__ == "__main__":
    main()
