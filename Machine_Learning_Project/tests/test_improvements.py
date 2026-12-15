"""Tests for the opt-in improvement helpers (they do not change saved models)."""

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, SGDClassifier
from sklearn.svm import LinearSVC

from images.linear_svm.train import build_model
from images.linear_svm.tuning import tune
from numerical.improvements import LogTargetRegressor
from text.improvements import predict_with_threshold, tune_decision_threshold


def test_log_target_regressor_round_trip():
    rng = np.random.RandomState(0)
    X = rng.rand(40, 1) * 10
    y = 100 * np.exp(X[:, 0] / 10)
    model = LogTargetRegressor(LinearRegression()).fit(X, y)
    predicted = model.predict(X)
    assert np.all(np.isfinite(predicted))
    assert np.corrcoef(predicted, y)[0, 1] > 0.9


def test_decision_threshold_tuning():
    class MarginModel:
        def decision_function(self, X):
            return np.asarray(X).ravel()

    X = np.array([-2.0, -1.0, 1.0, 2.0]).reshape(-1, 1)
    y = [0, 0, 1, 1]
    threshold, history = tune_decision_threshold(
        MarginModel(), X, y, thresholds=[-1.5, 0.0, 1.5]
    )
    assert threshold == pytest.approx(0.0)
    assert len(history) == 3
    assert list(predict_with_threshold(MarginModel(), X, threshold)) == [0, 0, 1, 1]


def test_image_linear_svm_builders():
    assert isinstance(build_model("linearsvc"), LinearSVC)
    assert isinstance(build_model("sgd"), SGDClassifier)
    with pytest.raises(ValueError):
        build_model("unknown")


def test_image_linear_svm_tuning():
    rng = np.random.RandomState(0)
    X = rng.randn(30, 4)
    y = (X[:, 0] > 0).astype(int)
    model, history, value, param_name = tune(
        X, y, X, y, C_values=(0.01, 0.1), alpha_values=(1e-3,)
    )
    assert param_name == "C"
    assert value in (0.01, 0.1)
    assert len(history) == 2
    assert model.predict(X).shape == (30,)
