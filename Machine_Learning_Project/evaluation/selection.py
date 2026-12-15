"""Optional k-fold model selection to replace a single validation split.

The saved models were tuned on one validation split (as required by the project
brief). This helper is provided for follow-up experiments that want a more stable
estimate; adopting it means retraining and re-scoring the models, so it does not
change any saved artifact by itself.
"""

from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import get_scorer
from sklearn.model_selection import KFold, StratifiedKFold


def _take(data, indices):
    """Index numpy arrays and pandas objects alike."""
    if hasattr(data, "iloc"):
        return data.iloc[indices]
    return np.asarray(data)[indices]


def cross_validated_grid_search(build_fn, X, y, param_grid, scoring="accuracy",
                                cv=5, random_state=42, stratified=False):
    """Grid search with k-fold CV over ``build_fn(**params)`` estimators.

    Parameters
    ----------
    build_fn : callable
        Must accept the keyword names in ``param_grid`` and return an untrained
        scikit-learn estimator. Wrap with ``functools.partial`` to fix other
        arguments (e.g. ``random_state``) that are not being searched.
    X, y : array-like
        Features and target. Both numpy arrays and pandas objects work.
    param_grid : dict[str, iterable]
        Parameter name -> values to try.
    scoring : str
        Any scikit-learn scorer name (default ``"accuracy"``; use e.g.
        ``"neg_root_mean_squared_error"`` for regression).
    cv : int
        Number of folds.
    stratified : bool
        Use ``StratifiedKFold`` instead of ``KFold`` (classification only).

    Returns
    -------
    (best_params, best_mean_score, history)
        ``history`` has one row per parameter combination with mean/std fold
        scores. Higher scores are always better (scikit-learn sign convention).
    """
    scorer = get_scorer(scoring)
    splitter_cls = StratifiedKFold if stratified else KFold
    splitter = splitter_cls(n_splits=cv, shuffle=True, random_state=random_state)

    names = list(param_grid)
    rows = []
    for values in product(*(param_grid[name] for name in names)):
        params = dict(zip(names, values))
        scores = []
        for train_idx, val_idx in splitter.split(X, y):
            model = build_fn(**params)
            model.fit(_take(X, train_idx), _take(y, train_idx))
            scores.append(scorer(model, _take(X, val_idx), _take(y, val_idx)))
        rows.append({**params,
                     "mean_score": float(np.mean(scores)),
                     "std_score": float(np.std(scores))})

    history = pd.DataFrame(rows)
    best = history.sort_values(
        ["mean_score"] + names, ascending=[False] + [True] * len(names)
    ).iloc[0]
    return {name: best[name] for name in names}, float(best["mean_score"]), history
