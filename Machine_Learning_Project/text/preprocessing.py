"""Text loading and cleaning for Part C (SMS Spam Collection)."""

import re
from pathlib import Path

import pandas as pd

# Embedded fallback keeps cleaning usable offline (no NLTK download needed).
_FALLBACK_STOP_WORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "you", "your", "he", "him",
    "his", "she", "her", "it", "its", "they", "them", "their", "this", "that",
    "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "a", "an", "the", "and", "but",
    "if", "or", "because", "as", "until", "while", "of", "at", "by", "for",
    "with", "about", "against", "between", "into", "through", "during", "before",
    "after", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under",
    "again", "further", "then", "once", "here", "there", "when", "where", "why",
    "how", "all", "any", "both", "each", "few", "more", "most", "other", "some",
    "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
}

try:
    import nltk
    from nltk.corpus import stopwords

    try:
        STOP_WORDS = set(stopwords.words("english"))
    except LookupError:
        try:
            nltk.download("stopwords", quiet=True)
            STOP_WORDS = set(stopwords.words("english"))
        except Exception:  # offline or read-only NLTK data directory
            STOP_WORDS = _FALLBACK_STOP_WORDS
except ImportError:  # pragma: no cover - fallback keeps the pipeline usable
    STOP_WORDS = _FALLBACK_STOP_WORDS


LABELS = {"ham": 0, "spam": 1}
CLASS_NAMES = ["ham", "spam"]


def load_data(path):
    """Read the original tab-separated SMSSpamCollection file."""
    path = Path(path)
    if path.is_dir():
        path = path / "SMSSpamCollection"
    frame = pd.read_csv(path, sep="\t", names=["label", "message"])
    frame["label_num"] = frame["label"].map(LABELS)
    return frame


def clean_text(text):
    """Lowercase, strip HTML, remove punctuation/numbers and English stopwords."""
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return " ".join(word for word in text.split() if word not in STOP_WORDS)
