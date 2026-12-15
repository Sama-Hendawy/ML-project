"""Opt-in dimensionality reduction for the 12,068-dimensional image features.

The enhanced descriptor vector is much wider than the augmented training set is
long (12,068 vs 7,752 rows), which invites overfitting and makes KNN expensive.
PCA is an optional experiment: it must be fitted on training features only and
requires retraining/re-scoring before any headline result changes.
"""

from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline


def build_pca_image_pipeline(estimator, variance=0.95, whiten=True, random_state=42):
    """Pipeline that keeps enough components to explain ``variance`` of the train set."""
    return Pipeline([
        ("pca", PCA(n_components=variance, whiten=whiten, svd_solver="randomized",
                    random_state=random_state)),
        ("clf", estimator),
    ])


def explained_variance_summary(X_train, variance=0.95, whiten=True, random_state=42):
    """Fit PCA once and report how many components the variance target needs."""
    pca = PCA(n_components=variance, whiten=whiten, svd_solver="randomized",
              random_state=random_state).fit(X_train)
    return {
        "n_components": int(pca.n_components_),
        "explained_variance": float(pca.explained_variance_ratio_.sum()),
        "input_features": int(pca.n_features_in_),
    }
