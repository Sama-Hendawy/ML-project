"""Smoke tests that the saved pickles still load and predict.

These tests skip cleanly when a model folder has not been generated yet, so the
unit tests remain useful in a fresh checkout.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from numerical.preprocessing import prepare_features
from text.preprocessing import clean_text

ROOT = Path(__file__).resolve().parents[1]


def _asset(path):
    if not path.exists():
        pytest.skip(f"saved artifact missing: {path.relative_to(ROOT)}")
    return path


def test_numerical_saved_models():
    directory = ROOT / "models" / "numerical"
    config = json.loads(_asset(directory / "config.json").read_text())
    preprocessor = joblib.load(_asset(directory / "preprocessor.pkl"))

    raw = pd.DataFrame([{
        "name": "Maruti Swift Dzire VDI", "year": 2014, "km_driven": 145500,
        "fuel": "Diesel", "seller_type": "Individual", "transmission": "Manual",
        "owner": "First Owner", "mileage": "23.4 kmpl", "engine": "1248 CC",
        "max_power": "74 bhp", "torque": "190Nm@ 2000rpm", "seats": 5,
    }])
    X = preprocessor.transform(prepare_features(raw))
    assert X.shape[1] == config["feature_count"]

    for filename in ("linear_regression.pkl", "knn_regressor.pkl"):
        model = joblib.load(_asset(directory / filename))
        assert np.isfinite(model.predict(X)).all()


def test_text_saved_models():
    directory = ROOT / "models" / "text"
    vectorizer = joblib.load(_asset(directory / "tfidf_vectorizer.pkl"))
    X = vectorizer.transform([clean_text("Congratulations! You won a gift card. Claim now!")])
    for filename in ("logistic_regression.pkl", "linear_svm.pkl", "voting_ensemble.pkl"):
        model = joblib.load(_asset(directory / filename))
        assert int(model.predict(X)[0]) in (0, 1)


def test_basic_image_saved_models():
    directory = ROOT / "models" / "images" / "basic"
    scaler = joblib.load(_asset(directory / "scaler.pkl"))
    X = scaler.transform(np.zeros((1, scaler.n_features_in_), dtype=np.float32))
    assert X.shape[1] == 1796
    for filename in ("logistic_regression.pkl", "knn_classifier.pkl", "kmeans.pkl"):
        model = joblib.load(_asset(directory / filename))
        assert len(model.predict(X)) == 1


def test_enhanced_image_saved_models():
    for version in ("enhanced_three", "enhanced_five"):
        directory = ROOT / "models" / "images" / version
        scaler = joblib.load(_asset(directory / "scaler.pkl"))
        assert scaler.n_features_in_ == 12068
        X = scaler.transform(np.zeros((1, scaler.n_features_in_), dtype=np.float32))
        for filename in ("logistic_regression.pkl", "linear_svm.pkl"):
            model = joblib.load(_asset(directory / filename))
            assert len(model.predict(X)) == 1


def test_saved_accuracy_matches_documented_results():
    basic = json.loads(_asset(ROOT / "models" / "images" / "basic" / "model_info.json").read_text())
    assert basic["test_accuracy"]["Logistic Regression"] == pytest.approx(0.5216, abs=1e-4)
    text_info = json.loads(_asset(ROOT / "models" / "text" / "model_info.json").read_text())
    assert text_info["test_accuracy"]["Linear SVM"] == pytest.approx(0.9856, abs=1e-4)
