"""Opt-in improvements for the Part A (vehicle price) pipeline.

Nothing here changes the saved models or the reported results; these helpers are
starting points for a follow-up experiment that would require retraining and
re-scoring on the held-out test set.
"""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.base import clone


class LogTargetRegressor(BaseEstimator, RegressorMixin):
    """Fit ``estimator`` on ``log1p(y)`` and invert predictions with ``expm1``.

    Linear regression on the raw INR target produces fan-shaped residuals and
    under-predicts expensive cars. Fitting on a log target often helps; this
    wrapper keeps the public ``fit``/``predict`` API so all existing evaluation
    helpers still work (metrics are computed in the original INR units).
    """

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, np.log1p(np.asarray(y, dtype=float)))
        return self

    def predict(self, X):
        return np.expm1(self.estimator_.predict(X))


def drop_raw_name(features):
    """Drop the high-cardinality raw ``name`` column, keeping engineered ``brand``.

    One-hot encoding every distinct car name creates mostly-unique columns
    (2,190 features total) that add noise, especially for KNN. Apply this to the
    output of ``prepare_features`` *before* ``build_preprocessor`` to collapse the
    design matrix; the saved preprocessor expects the original schema.
    """
    return features.drop(columns=["name"], errors="ignore")
