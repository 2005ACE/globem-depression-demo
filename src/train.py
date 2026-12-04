"""Steps 5-6 - Tune models with participant-grouped CV on the training participants only.

Run (from src/):  ../.venv/bin/python train.py --target y_dep_subscale [--feature-set v2_primary]
                  ../.venv/bin/python train.py --target y_phq4_total   (secondary label)

The held-out test participants are never passed to GridSearchCV. Fitted pipelines are saved
to outputs/models/<feature_set>/ (git-ignored). The model chosen for the final comparison is decided here,
from cross-validation only, and written to reports/runs/<feature_set>/tables/selected_model_<target>.json.
"""
from __future__ import annotations

import argparse
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from build_dataset import FEATURE_SETS, features_for
from common import load_config, run_dirs, save_json
from preprocess import make_preprocessor
from split import assign, load_split

# scipy>=1.15 warns about an lbfgs option sklearn 1.5 still passes; harmless (models converge).
warnings.filterwarnings("ignore", message="Unknown solver options: iprint")
os.environ["PYTHONWARNINGS"] = "ignore::UserWarning:sklearn.metrics._classification"

SCORING = {"balanced_accuracy": "balanced_accuracy", "roc_auc": "roc_auc",
           "average_precision": "average_precision", "f1": "f1",
           "precision": "precision", "recall": "recall"}


def model_specs(cfg):
    pre = lambda scale: make_preprocessor(cfg["max_feature_missing"], scale)
    seed = cfg["random_seed"]
    return {
        "dummy": (Pipeline(pre(False) + [("clf", DummyClassifier(strategy="prior"))]), {}),
        "logistic_regression": (
            Pipeline(pre(True) + [("clf", LogisticRegression(penalty="l2", solver="lbfgs",
                                                              max_iter=5000, random_state=seed))]),
            {"clf__C": [0.01, 0.1, 1, 10], "clf__class_weight": [None, "balanced"]}),
        "random_forest": (
            Pipeline(pre(False) + [("clf", RandomForestClassifier(n_estimators=300, n_jobs=1,
                                                                   random_state=seed))]),
            {"clf__max_depth": [5, 10, None], "clf__min_samples_leaf": [2, 5, 10],
             "clf__class_weight": [None, "balanced"]}),
    }


def cv_splits(train_df: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    folds = []
    for k in sorted(train_df.cv_fold.unique()):
        tr = np.where(train_df.cv_fold.to_numpy() != k)[0]
        va = np.where(train_df.cv_fold.to_numpy() == k)[0]
        assert not set(train_df.pid.iloc[tr]) & set(train_df.pid.iloc[va]), "pid leak across CV folds"
        folds.append((tr, va))
    return folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="y_dep_subscale", choices=["y_dep_subscale", "y_phq4_total"])
    ap.add_argument("--feature-set", default=None, choices=list(FEATURE_SETS))
    args = ap.parse_args()
    cfg = load_config(writes="train")
    fs = args.feature_set or cfg["feature_set"]
    feats = features_for(fs)
    D = run_dirs(cfg, fs)
    print(f"feature set {fs}: {len(feats)} features")
    df = assign(pd.read_parquet(cfg["outputs_dir"] / f"examples_{cfg['year']}.parquet"), load_split(cfg))
    train = df[df.partition == "train"].reset_index(drop=True)
    X, y = train[feats], train[args.target].astype(int)
    folds = cv_splits(train)
    mdir = D["models"]

    summary, all_cv = [], []
    for name, (pipe, grid) in model_specs(cfg).items():
        t0 = time.time()
        gs = GridSearchCV(pipe, grid or {"clf__strategy": ["prior"]}, scoring=SCORING,
                          refit="balanced_accuracy", cv=folds, n_jobs=cfg["n_jobs"],
                          return_train_score=False, error_score="raise")
        gs.fit(X, y)
        res = pd.DataFrame(gs.cv_results_)
        res = res[["params"] + [c for c in res.columns if c.startswith(("mean_test_", "std_test_"))]]
        res.insert(0, "model", name)
        all_cv.append(res)
        b = gs.best_index_
        row = {"model": name, "best_params": {k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
               "n_configs": len(res), "fit_seconds": round(time.time() - t0, 1)}
        for s in SCORING:
            row[f"cv_{s}_mean"] = round(res.loc[b, f"mean_test_{s}"], 4)
            row[f"cv_{s}_std"] = round(res.loc[b, f"std_test_{s}"], 4)
        summary.append(row)
        joblib.dump(gs.best_estimator_, mdir / f"{args.target}__{name}.joblib")
        print(f"{name:20s} BA={row['cv_balanced_accuracy_mean']:.3f}±{row['cv_balanced_accuracy_std']:.3f} "
              f"AUC={row['cv_roc_auc_mean']:.3f} params={row['best_params']} ({row['fit_seconds']}s)")

    T = D["tables"]
    s = pd.DataFrame(summary)
    s.to_csv(T / f"cv_best_{args.target}.csv", index=False)
    pd.concat(all_cv).to_csv(T / f"cv_grid_{args.target}.csv", index=False)
    cand = s[s.model != "dummy"].sort_values("cv_balanced_accuracy_mean", ascending=False)
    selected = cand.iloc[0]
    save_json({"target": args.target, "feature_set": fs, "n_features": len(feats),
               "status": FEATURE_SETS[fs]["status"], "selected_model": selected.model,
               "rule": "highest mean participant-grouped CV balanced accuracy (dummy excluded)",
               "best_params": selected.best_params, "cv_balanced_accuracy_mean": selected.cv_balanced_accuracy_mean,
               "threshold": 0.5, "n_train_examples": len(train), "n_train_participants": int(train.pid.nunique()),
               "train_prevalence": round(float(y.mean()), 4)},
              T / f"selected_model_{args.target}.json")
    print("selected:", selected.model)


if __name__ == "__main__":
    main()
