"""Shared by the notebook and the app, so cleaning is identical in both."""
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Negations flip sentiment ("not good"), so they must NOT be removed.
NEGATIONS = {"no", "not", "nor", "never", "none", "nothing", "cannot", "without", "neither"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATIONS
TEXT_NAMES = ["verified_reviews", "reviewtext", "review_text", "review", "reviews.text", "text", "content"]
LABEL_NAMES = ["feedback", "sentiment", "label", "positive", "rating", "overall", "score", "stars"]
DATA_DIR = Path(__file__).parent / "data"


def clean_text(text):
    text = str(text).lower().replace("â€™", "'")
    text = re.sub(r"<.*?>|http\S+|www\.\S+", " ", text)
    text = text.replace("can't", "can not").replace("won't", "will not")
    text = re.sub(r"n't\b", " not", text)
    words = re.sub(r"[^a-z\s]", " ", text).split()
    return " ".join(w for w in words if w not in STOP_WORDS and len(w) > 1)


def _find(columns, names):
    lookup = {c.lower().strip(): c for c in columns}
    for name in names:
        if name in lookup:
            return lookup[name]
    raise ValueError(f"Column not found. Available: {list(columns)}. Add its name in utils.py")


def _to_label(column):
    """Return 'positive' / 'negative' (neutral rows become NaN)."""
    numbers = pd.to_numeric(column, errors="coerce")
    if numbers.notna().mean() > 0.9:
        values = set(numbers.dropna().unique())
        if values <= {0, 1}:
            return numbers.map({1: "positive", 0: "negative"})
        if max(values) >= 3 and min(values) >= 1 and max(values) <= 5:
            return numbers.map({1: "negative", 2: "negative", 4: "positive", 5: "positive"})
        raise ValueError(f"Unknown label values: {values}")
    words = column.astype(str).str.lower().str.strip()
    return words.map({"positive": "positive", "pos": "positive",
                      "negative": "negative", "neg": "negative"})


def load_data():
    files = sorted(DATA_DIR.glob("*.csv"))
    if not files:
        raise FileNotFoundError("Put the Kaggle CSV inside the data/ folder")
    raw = pd.read_csv(files[0])
    text_col, label_col = _find(raw.columns, TEXT_NAMES), _find(raw.columns, LABEL_NAMES)
    print(f"File: {files[0].name} | text: {text_col} | label: {label_col}")
    df = pd.DataFrame({"review": raw[text_col], "sentiment": _to_label(raw[label_col])})
    df = df.dropna().drop_duplicates()
    df["clean"] = df["review"].apply(clean_text)
    return df[df["clean"] != ""].reset_index(drop=True)

