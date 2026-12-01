"""Preprocessing pieces that are fitted on training data only (inside scikit-learn Pipelines)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def _inf_to_nan(X):
    X = np.asarray(X, dtype=float).copy()
    X[~np.isfinite(X)] = np.nan
    return X


class DropSparseOrConstant(BaseEstimator, TransformerMixin):
    """Drop columns that are too often missing or constant, judged on the training fold only."""

    def __init__(self, max_missing: float = 0.5):
        self.max_missing = max_missing

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        miss = np.isnan(X).mean(axis=0)
        with np.errstate(all="ignore"):
            spread = np.nanmax(X, axis=0) - np.nanmin(X, axis=0)
        self.keep_ = (miss <= self.max_missing) & (np.nan_to_num(spread, nan=0.0) > 0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.keep_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features)[self.keep_]


def make_preprocessor(max_missing: float, scale: bool) -> list[tuple]:
    steps = [("inf_to_nan", FunctionTransformer(_inf_to_nan, feature_names_out="one-to-one")),
             ("drop_sparse_constant", DropSparseOrConstant(max_missing)),
             ("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return steps


def output_feature_names(pipe: Pipeline, input_names: list[str]) -> list[str]:
    """Names after drop + imputer (with missingness indicators)."""
    kept = np.asarray(input_names)[pipe.named_steps["drop_sparse_constant"].keep_]
    imp = pipe.named_steps["impute"]
    names = list(kept)
    if imp.indicator_ is not None:
        names += [f"missing__{kept[i]}" for i in imp.indicator_.features_]
    return names


class CorrelationScreen(BaseEstimator, TransformerMixin):
    """Unsupervised redundancy screen fitted on the TRAINING rows only (improvement round,
    corrected run; docs/improvement_results.md section "Correction").

    The first `n_keep` columns (baseline features) are always kept. Each later (candidate)
    column, in order, is kept only if its |Spearman rho| with every baseline column and every
    already-kept candidate is below `limit` on the training rows (pairwise-complete values).
    Because it sits inside the Pipeline, GridSearchCV refits it in every inner and outer fold.
    """

    def __init__(self, n_keep: int, limit: float = 0.85):
        self.n_keep = n_keep
        self.limit = limit

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        rho = pd.DataFrame(X).corr(method="spearman").to_numpy()
        keep = list(range(self.n_keep))
        for j in range(self.n_keep, X.shape[1]):
            r = np.abs(rho[j, keep])
            if np.all(np.nan_to_num(r, nan=0.0) < self.limit):
                keep.append(j)
        self.keep_ = np.zeros(X.shape[1], dtype=bool)
        self.keep_[keep] = True
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.keep_]
