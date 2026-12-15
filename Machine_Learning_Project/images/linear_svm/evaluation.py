"""Evaluate the enhanced-image linear model on the held-out set."""

from evaluation.metrics import evaluate_classifier


def evaluate(y_true, y_pred, class_names):
    """Accuracy, confusion matrix and per-class precision/recall/F1."""
    return evaluate_classifier(y_true, y_pred, list(class_names))
