"""Opt-in improvements for the SMS spam pipeline (requires retraining to adopt)."""

import re

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from text.preprocessing import STOP_WORDS

# Removing "not"/"no" can invert meaning ("not a scam" -> "scam").
NEGATIONS = {
    "no", "nor", "not", "never", "none", "nobody", "nothing", "neither",
    "cannot", "without", "don't", "isn't", "aren't", "wasn't", "weren't",
    "won't", "wouldn't", "couldn't", "shouldn't", "haven't", "hasn't", "hadn't",
}


def clean_text_keep_negations(text):
    """Same cleaning as ``clean_text`` but keeps negation words."""
    cleaned = str(text).lower()
    cleaned = re.sub(r"<.*?>", " ", cleaned)
    cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
    stop_words = STOP_WORDS - NEGATIONS
    return " ".join(word for word in cleaned.split() if word not in stop_words)


def tune_decision_threshold(model, X_val, y_val, thresholds=None, positive_label=1):
    """Pick the decision threshold with the best validation F1.

    Linear SVMs have no calibrated probabilities; ``decision_function`` scores
    can still be thresholded to trade missed spam against false positives.
    Returns ``(best_threshold, history)``.
    """
    scores = np.asarray(model.decision_function(X_val), dtype=float)
    if thresholds is None:
        thresholds = np.linspace(scores.min(), scores.max(), 200)
    truth = (np.asarray(y_val) == positive_label).astype(int)
    rows = []
    for threshold in thresholds:
        predicted = (scores >= threshold).astype(int)
        rows.append({"threshold": float(threshold),
                     "val_f1": float(f1_score(truth, predicted, zero_division=0))})
    history = pd.DataFrame(rows)
    best = history.sort_values(["val_f1", "threshold"], ascending=[False, True]).iloc[0]
    return float(best["threshold"]), history


def predict_with_threshold(model, X, threshold):
    """Classify with an explicit threshold on ``decision_function`` scores."""
    return (np.asarray(model.decision_function(X)) >= threshold).astype(int)
