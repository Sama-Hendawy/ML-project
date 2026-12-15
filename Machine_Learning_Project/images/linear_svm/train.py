"""Train the linear-margin classifier used by the two enhanced image experiments.

The notebooks used two equivalent linear estimators:

* ``linearsvc`` - ``LinearSVC(C=...)`` for the enhanced **3-class** model;
* ``sgd`` - ``SGDClassifier(loss="hinge", alpha=...)`` for the enhanced **5-class**
  model, chosen because it is faster on the 12,068-feature matrix.

Both expose ``decision_function`` and produce a linear decision boundary, so a single
module can cover both saved models. This module does not touch any data - it only builds
and fits estimators, which keeps it import-safe for the GUI and tests.
"""

from sklearn.linear_model import SGDClassifier
from sklearn.svm import LinearSVC

DEFAULT_C = 0.0003
DEFAULT_ALPHA = 3e-6
MAX_ITER = 5000
RANDOM_STATE = 42


def build_model(estimator="linearsvc", C=DEFAULT_C, alpha=DEFAULT_ALPHA,
                max_iter=MAX_ITER, random_state=RANDOM_STATE, n_jobs=-1):
    """Build (but do not fit) a linear classifier."""
    if estimator == "linearsvc":
        return LinearSVC(C=C, random_state=random_state, max_iter=max_iter)
    if estimator == "sgd":
        return SGDClassifier(
            loss="hinge", alpha=alpha, max_iter=max_iter, tol=1e-3,
            random_state=random_state, n_jobs=n_jobs,
        )
    raise ValueError(f"Unknown estimator {estimator!r}; use 'linearsvc' or 'sgd'.")


def train_model(X_train, y_train, estimator="linearsvc", C=DEFAULT_C,
                alpha=DEFAULT_ALPHA, max_iter=MAX_ITER,
                random_state=RANDOM_STATE, n_jobs=-1):
    """Fit a linear image model on the given training arrays."""
    model = build_model(estimator, C, alpha, max_iter, random_state, n_jobs)
    return model.fit(X_train, y_train)
