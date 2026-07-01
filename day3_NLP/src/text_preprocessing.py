"""
Day 3 - NLP Level
Text preprocessing pipeline: tokenization, stopword removal, and a
lightweight rule-based stemmer.

Implemented without external NLP libraries (no internet access available to
install nltk/spaCy in this environment) so everything here is transparent,
inspectable, pure-Python logic.
"""
import re
import string

# A reasonably complete English stopword list (hand-curated, no nltk dependency)
STOPWORDS = set("""
a about above after again against all am an and any are aren't as at be
because been before being below between both but by can't cannot could
couldn't did didn't do does doesn't doing don't down during each few for
from further had hadn't has hasn't have haven't having he he'd he'll he's
her here here's hers herself him himself his how how's i i'd i'll i'm i've
if in into is isn't it it's its itself let's me more most mustn't my
myself no nor not of off on once only or other ought our ours ourselves
out over own same shan't she she'd she'll she's should shouldn't so some
such than that that's the their theirs them themselves then there there's
these they they'd they'll they're they've this those through to too under
until up very was wasn't we we'd we'll we're we've were weren't what what's
when when's where where's which while who who's whom why why's with won't
would wouldn't you you'd you'll you're you've your yours yourself yourselves
""".split())

PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def clean_text(text: str) -> str:
    text = text.lower()
    text = text.translate(PUNCT_TABLE)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str):
    return clean_text(text).split()


def remove_stopwords(tokens):
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def simple_stem(word: str) -> str:
    """Lightweight rule-based stemmer (Porter-style suffix stripping,
    simplified). Not a substitute for a full Porter/Snowball stemmer, but
    transparent and dependency-free."""
    suffixes = ["ational", "ization", "fulness", "iveness", "ousness",
                "ing", "edly", "ies", "ied", "es", "ed", "ly", "s"]
    for suf in suffixes:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            return word[: -len(suf)]
    return word


def preprocess(text: str, stem=True):
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    if stem:
        tokens = [simple_stem(t) for t in tokens]
    return tokens


def preprocess_corpus(texts, stem=True):
    return [" ".join(preprocess(t, stem=stem)) for t in texts]


if __name__ == "__main__":
    import pandas as pd
    import os

    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_PATH = os.path.join(CURRENT_DIR, "..", "data", "customer_reviews.csv")
    OUTPUT_PATH = os.path.join(CURRENT_DIR, "..", "outputs", "preprocessed_reviews.csv")

    df = pd.read_csv(DATA_PATH)

    sample = df["review_text"].iloc[0]
    print("Original:", sample)
    print("Tokenized:", tokenize(sample))
    print("Stopwords removed:", remove_stopwords(tokenize(sample)))
    print("Stemmed:", preprocess(sample))

    processed = preprocess_corpus(df["review_text"].tolist())
    df["processed_text"] = processed

    df.to_csv(OUTPUT_PATH, index=False)

    print(f"\nSaved preprocessed corpus ({len(df)} rows) to {OUTPUT_PATH}")