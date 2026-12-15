"""Load and use a saved enhanced-image linear model."""

import joblib
import numpy as np


def predict(model, X):
    """Return integer class indices."""
    return model.predict(X)


def decision_scores(model, X):
    """Margin scores - a useful uncalibrated confidence signal."""
    return model.decision_function(X)


def load_model(path):
    """Reload a pickled LinearSVC or SGDClassifier."""
    return joblib.load(path)


def predicted_class(model, X, classes):
    """Return the class name for a single sample."""
    index = int(np.asarray(model.predict(X)).ravel()[0])
    return classes[index]
