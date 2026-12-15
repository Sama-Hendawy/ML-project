"""Shared metrics, comparison tables and optional k-fold selection."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from evaluation.comparison import comparison_table
from evaluation.metrics import comparison_table as reexported_comparison_table
from evaluation.metrics import evaluate_classifier, regression_metrics
from evaluation.selection import cross_validated_grid_search


def test_comparison_table_is_reexported_once():
    assert comparison_table is reexported_comparison_table


def test_comparison_table_classification_sorted_by_accuracy():
    results = {
        "weak": {"accuracy": 0.6, "macro_f1": 0.5, "weighted_f1": 0.55},
        "strong": {"accuracy": 0.9, "macro_f1": 0.85, "weighted_f1": 0.88},
    }
    assert list(comparison_table(results).index) == ["strong", "weak"]


def test_comparison_table_regression_sorted_by_rmse():
    results = {
        "A": {"MAE": 1.0, "RMSE": 2.0, "R2": 0.9},
        "B": {"MAE": 2.0, "RMSE": 3.0, "R2": 0.8},
    }
    assert list(comparison_table(results).index) == ["A", "B"]


def test_regression_metrics():
    metrics = regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 5.0]))
    assert metrics["MAE"] == pytest.approx(2 / 3)
    assert metrics["RMSE"] == pytest.approx(np.sqrt(4 / 3))
    assert metrics["R2"] == pytest.approx(-1.0)


def test_evaluate_classifier_returns_per_class_frame():
    result = evaluate_classifier([0, 1, 1, 0], [0, 1, 0, 0], ["ham", "spam"])
    assert result["accuracy"] == pytest.approx(0.75)
    assert result["confusion_matrix"].shape == (2, 2)
    assert "f1-score" in result["per_class"].columns


def test_cross_validated_grid_search():
    rng = np.random.RandomState(0)
    X = rng.randn(40, 2)
    y = (X[:, 0] > 0).astype(int)
    best, score, history = cross_validated_grid_search(
        lambda C: LogisticRegression(C=C, max_iter=200),
        X, y, {"C": [0.1, 1.0]}, cv=3, stratified=True,
    )
    assert set(best) == {"C"}
    assert len(history) == 2
    assert 0.0 <= score <= 1.0
