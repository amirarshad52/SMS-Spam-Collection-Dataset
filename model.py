"""Portable inference for character TF-IDF and a binary linear SVM."""
import gzip
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def normalize(text):
    return " ".join(text.lower().split())


def load():
    with gzip.open(ROOT / "model.json.gz", "rt", encoding="utf8") as f:
        return json.load(f)


def predict(text, model):
    text = normalize(text)
    features = model["features"]
    counts = Counter(text[i:i+n] for n in range(3, 6)
                     for i in range(len(text)-n+1))
    dot = norm = 0.
    for gram, count in counts.items():
        if gram in features:
            idf, weight = features[gram]
            tfidf = (1 + math.log(count)) * idf
            dot += tfidf * weight
            norm += tfidf ** 2
    if not norm:
        return "unknown"
    return "spam" if model["bias"] + dot / math.sqrt(norm) > 0 else "ham"
