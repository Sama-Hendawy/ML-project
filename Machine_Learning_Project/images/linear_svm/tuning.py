"""Tune the enhanced image linear model on the validation split only.

This is the modular equivalent of the inline grid searches in
``notebooks/images/enhanced_three/03_modeling_evaluation.ipynb`` (C grid with
``LinearSVC``) and ``notebooks/images/enhanced_five/03_modeling_evaluation.ipynb``
(alpha grid with ``SGDClassifier``).
"""

import pandas as pd
from sklearn.metrics import accuracy_score

from images.linear_svm.train import MAX_ITER, RANDOM_STATE, build_model

C_VALUES = (0.0001, 0.0003, 0.0005, 0.001, 0.003)
ALPHA_VALUES = (1e-6, 3e-6, 1e-5, 3e-5, 1e-4)


def tune(X_train, y_train, X_val, y_val, estimator="linearsvc",
         C_values=C_VALUES, alpha_values=ALPHA_VALUES,
         max_iter=MAX_ITER, random_state=RANDOM_STATE, n_jobs=-1):
    """Return ``(best_model, history, best_value, param_name)``.

    ``param_name`` is ``"C"`` for ``linearsvc`` and ``"alpha"`` for ``sgd``; it is
    returned so callers can write the correct key into ``model_info.json``.
    Ties are broken by preferring the smaller (more regularized) value.
    """
    if estimator == "linearsvc":
        param_name, values = "C", C_values
    elif estimator == "sgd":
        param_name, values = "alpha", alpha_values
    else:
        raise ValueError(f"Unknown estimator {estimator!r}; use 'linearsvc' or 'sgd'.")

    rows = []
    for value in values:
        kwargs = {param_name: value}
        model = build_model(
            estimator=estimator, max_iter=max_iter, random_state=random_state,
            n_jobs=n_jobs, **kwargs,
        ).fit(X_train, y_train)
        rows.append({
            param_name: value,
            "val_accuracy": accuracy_score(y_val, model.predict(X_val)),
        })

    history = pd.DataFrame(rows)
    best = history.sort_values(["val_accuracy", param_name], ascending=[False, True]).iloc[0]
    best_value = float(best[param_name])
    best_model = build_model(
        estimator=estimator, max_iter=max_iter, random_state=random_state,
        n_jobs=n_jobs, **{param_name: best_value},
    ).fit(X_train, y_train)
    return best_model, history, best_value, param_name


tune_linear_svm = tune
