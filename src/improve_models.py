"""Model definitions and feature sets for the improvement round (docs/improvement_plan.md)."""
from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from build_dataset import V2
from preprocess import CorrelationScreen, DropSparseOrConstant, _inf_to_nan, make_preprocessor
from temporal_features import CANDIDATES, NEW_FEATURES, REDUNDANCY_LIMIT

BASELINE_FEATURES = list(V2)                                  # 21, unchanged frozen-model inputs
TEMPORAL_FEATURES = BASELINE_FEATURES + list(NEW_FEATURES)    # 21 + 5 = 26 (5 kept by the ORIGINAL, pre-split screen)
ALL_CANDIDATE_FEATURES = BASELINE_FEATURES + list(CANDIDATES)  # 21 + 10 = 31 (corrected run screens in-fold)

# Same pipeline and grid as the existing logistic-regression baseline (train.py).
LR_GRID = {"clf__C": [0.01, 0.1, 1, 10], "clf__class_weight": [None, "balanced"]}
# Small gradient-boosting grid (8 combinations). Shallow trees, many-row leaves and L2
# regularization because there are only ~900-1,350 rows and ~20% positives.
HGB_GRID = {"clf__max_depth": [2, 3], "clf__max_iter": [100, 300], "clf__min_samples_leaf": [20, 50]}
HGB_FIXED = dict(learning_rate=0.05, l2_regularization=1.0, class_weight="balanced",
                 early_stopping=False, random_state=42)


def _screen(n_keep):
    return [] if n_keep is None else [("correlation_screen", CorrelationScreen(n_keep, REDUNDANCY_LIMIT))]


def make_lr(max_missing: float, seed: int = 42, screen_keep: int | None = None, **params) -> Pipeline:
    clf = LogisticRegression(penalty="l2", solver="lbfgs", max_iter=5000, random_state=seed)
    pre = make_preprocessor(max_missing, scale=True)
    steps = pre[:1] + _screen(screen_keep) + pre[1:]     # inf->nan, [screen], drop, impute, scale
    return Pipeline(steps + [("clf", clf)]).set_params(**params)


def make_hgb(max_missing: float, screen_keep: int | None = None, **params) -> Pipeline:
    """inf -> NaN, drop sparse/constant columns (fit on training fold), then gradient boosting,
    which handles remaining missing values natively (no imputation or scaling needed)."""
    steps = [("inf_to_nan", FunctionTransformer(_inf_to_nan))] + _screen(screen_keep) + [
             ("drop_sparse_constant", DropSparseOrConstant(max_missing)),
             ("clf", HistGradientBoostingClassifier(**HGB_FIXED))]
    return Pipeline(steps).set_params(**params)


CONFIGS = {
    "A": {"label": "A: logistic regression, baseline features", "model": "logistic_regression",
          "features": BASELINE_FEATURES, "make": make_lr, "grid": LR_GRID},
    "B": {"label": "B: logistic regression, + temporal features", "model": "logistic_regression",
          "features": TEMPORAL_FEATURES, "make": make_lr, "grid": LR_GRID},
    "C": {"label": "C: gradient boosting, baseline features", "model": "hist_gradient_boosting",
          "features": BASELINE_FEATURES, "make": make_hgb, "grid": HGB_GRID},
    "D": {"label": "D: gradient boosting, + temporal features", "model": "hist_gradient_boosting",
          "features": TEMPORAL_FEATURES, "make": make_hgb, "grid": HGB_GRID},
}


# Corrected run: B and D receive the baseline + all 10 candidates and the redundancy screen is
# fitted inside every (inner and outer) training fold. A and C are unchanged.
N_BASE = len(BASELINE_FEATURES)
CONFIGS_IN_FOLD_SCREEN = {
    "A": CONFIGS["A"],
    "B": {**CONFIGS["B"], "label": "B: logistic regression, + temporal candidates screened in-fold",
          "features": ALL_CANDIDATE_FEATURES, "make": lambda mm, **p: make_lr(mm, screen_keep=N_BASE, **p)},
    "C": CONFIGS["C"],
    "D": {**CONFIGS["D"], "label": "D: gradient boosting, + temporal candidates screened in-fold",
          "features": ALL_CANDIDATE_FEATURES, "make": lambda mm, **p: make_hgb(mm, screen_keep=N_BASE, **p)},
}
