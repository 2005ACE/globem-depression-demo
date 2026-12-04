"""Step 3 of the improvement round: the four-configuration comparison (docs/improvement_plan.md).

Run (from src/):  ../.venv/bin/python -W ignore improve_compare.py

Nested participant-grouped CV, separately within each development year:
  * outer: the fixed 5 development folds (dev_common.py) -> reported DEVELOPMENT scores;
  * inner: 3 participant-grouped folds inside each outer-training part -> hyperparameter tuning
    (GridSearchCV, refit on balanced accuracy). The outer validation fold is never seen during
    tuning. Threshold 0.5 throughout.
No Year 4 data and no Year 2 test participants are loaded. Refuses to overwrite earlier results.
Outputs (aggregate): reports/runs/improvement/comparison/{tables,figures}
"""
from __future__ import annotations

import argparse
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from common import load_config, save_json
from dev_common import DEV_YEARS, TARGET, fold_indices
from evaluate import THRESHOLD, metrics
import improve_models
from improve_models import HGB_FIXED, make_lr
from temporal_features import NEW_FEATURES, with_temporal

warnings.filterwarnings("ignore")
INNER_FOLDS = 3
METRICS = ["balanced_accuracy", "average_precision", "roc_auc", "precision", "recall"]
# Selection rule (fixed in the plan before running)
MIN_MEAN_GAIN = 0.02
MIN_FOLDS_IMPROVED = 4
SIMPLICITY_ORDER = ["A", "B", "C", "D"]
COLORS = {"A": "#52514e", "B": "#2a78d6", "C": "#eb6834", "D": "#1b9e77"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e4e3df", lw=0.6); ax.set_axisbelow(True)


def nested(cfg, d, key):
    spec = CONFIGS[key]  # set in main()
    X, y, groups = d[spec["features"]], d[TARGET].astype(int).to_numpy(), d.pid.to_numpy()
    folds, grids = [], []
    for k, (tr, va) in enumerate(fold_indices(d)):
        inner = list(StratifiedGroupKFold(INNER_FOLDS, shuffle=True, random_state=cfg["random_seed"])
                     .split(tr, y[tr], groups[tr]))
        for itr, iva in inner:
            assert not set(groups[tr][itr]) & set(groups[tr][iva])
        gs = GridSearchCV(spec["make"](cfg["max_feature_missing"]), spec["grid"], scoring="balanced_accuracy",
                          cv=inner, refit=True, n_jobs=cfg["n_jobs"], error_score="raise")
        gs.fit(X.iloc[tr], y[tr])
        p_va = gs.predict_proba(X.iloc[va])[:, 1]
        p_tr = gs.predict_proba(X.iloc[tr])[:, 1]
        m = metrics(y[va], p_va)
        folds.append({"config": key, "fold": k, "train_balanced_accuracy": balanced_accuracy_score(y[tr], p_tr >= THRESHOLD),
                      "inner_cv_balanced_accuracy": gs.best_score_, **{s: m[s] for s in METRICS},
                      "prevalence": float(y[va].mean()), "predicted_positive_rate": float((p_va >= THRESHOLD).mean()),
                      "n_val_participants": len(set(groups[va])), "n_val_examples": len(va),
                      "best_params": json.dumps({p.replace("clf__", ""): v for p, v in gs.best_params_.items()})})
        scr = gs.best_estimator_.named_steps.get("correlation_screen")
        if scr is not None:
            n = len(improve_models.BASELINE_FEATURES)
            folds[-1]["kept_candidates"] = json.dumps(
                [c for c, kept in zip(spec["features"][n:], scr.keep_[n:]) if kept])
        r = pd.DataFrame(gs.cv_results_)
        for _, row in r.iterrows():
            grids.append({"config": key, "outer_fold": k,
                          "params": json.dumps({p.replace("clf__", ""): v for p, v in row.params.items()}),
                          "inner_mean_balanced_accuracy": round(row.mean_test_score, 4),
                          "inner_std_balanced_accuracy": round(row.std_test_score, 4), "rank": int(row.rank_test_score)})
    return folds, grids


def reference_fixed(cfg, d):
    """Reference only (not a candidate): the frozen baseline hyperparameters, untuned."""
    X, y = d[CONFIGS["A"]["features"]], d[TARGET].astype(int).to_numpy()
    out = []
    for k, (tr, va) in enumerate(fold_indices(d)):
        est = make_lr(cfg["max_feature_missing"], clf__C=0.01, clf__class_weight="balanced").fit(X.iloc[tr], y[tr])
        out.append(balanced_accuracy_score(y[va], est.predict_proba(X.iloc[va])[:, 1] >= THRESHOLD))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite existing results (must be reported)")
    ap.add_argument("--screening", choices=["pre_split", "in_fold"], default="in_fold",
                    help="pre_split = ORIGINAL run (screen computed on all development rows before "
                         "splitting; kept for the record); in_fold = corrected run (screen fitted inside folds)")
    a = ap.parse_args()
    cfg = load_config(writes="improve_compare")
    global CONFIGS
    if a.screening == "pre_split":
        CONFIGS = improve_models.CONFIGS
        out = cfg["reports_dir"] / "runs" / "improvement" / "comparison"
    else:
        CONFIGS = improve_models.CONFIGS_IN_FOLD_SCREEN
        out = cfg["reports_dir"] / "runs" / "improvement" / "comparison_in_fold_screening"
    if (out / "tables" / "summary.csv").exists() and not a.force:
        raise SystemExit("Comparison results exist; the plan allows one run (use --force only for a reported bug fix).")
    (out / "tables").mkdir(parents=True, exist_ok=True); (out / "figures").mkdir(exist_ok=True)

    save_json({"target": TARGET, "threshold": THRESHOLD, "dev_years": DEV_YEARS, "inner_folds": INNER_FOLDS,
               "outer_folds": "fixed development folds (dev_common.py); Year 2 = existing CV folds of the 168 training participants",
               "screening": a.screening,
               "new_temporal_features": NEW_FEATURES if a.screening == "pre_split" else
               "all 10 candidates (temporal_features.CANDIDATES), screened inside each training fold; see screen_choices.csv", "hgb_fixed_params": HGB_FIXED,
               "selection_rule": {"min_mean_ba_gain": MIN_MEAN_GAIN, "min_folds_improved": MIN_FOLDS_IMPROVED,
                                  "ap_not_lower_on_average": True, "must_hold_in": DEV_YEARS,
                                  "simplicity_order": SIMPLICITY_ORDER},
               "configs": {k: {"label": v["label"], "model": v["model"], "n_features": len(v["features"]),
                               "features": v["features"], "grid": {k2: list(v2) for k2, v2 in v["grid"].items()}} for k, v in CONFIGS.items()}},
              out / "tables" / "configurations.json")

    F, G, ref = [], [], []
    for year in DEV_YEARS:
        d = with_temporal(cfg, year)
        for key in CONFIGS:
            f, g = nested(cfg, d, key)
            F += [dict(r, year=year) for r in f]; G += [dict(r, year=year) for r in g]
            fb = pd.DataFrame(f)
            print(f"{year} {key}: val BA {fb.balanced_accuracy.mean():.3f}±{fb.balanced_accuracy.std():.3f} "
                  f"train BA {fb.train_balanced_accuracy.mean():.3f} AP {fb.average_precision.mean():.3f}")
        ref += [{"year": year, "fold": k, "balanced_accuracy": v} for k, v in enumerate(reference_fixed(cfg, d))]
    F, G, R = pd.DataFrame(F), pd.DataFrame(G), pd.DataFrame(ref)
    F.round(4).to_csv(out / "tables" / "folds.csv", index=False)
    G.to_csv(out / "tables" / "inner_grid_all_hyperparameters.csv", index=False)
    R.round(4).to_csv(out / "tables" / "reference_frozen_hyperparameters_untuned.csv", index=False)

    num = ["train_balanced_accuracy", "inner_cv_balanced_accuracy"] + METRICS + ["prevalence", "predicted_positive_rate"]
    S = F.groupby(["year", "config"])[num].agg(["mean", "std"]).round(4)
    S.columns = ["_".join(c) for c in S.columns]
    S = S.reset_index(); S.insert(2, "label", S.config.map(lambda k: CONFIGS[k]["label"]))
    S.insert(3, "n_features", S.config.map(lambda k: len(CONFIGS[k]["features"])))
    S.to_csv(out / "tables" / "summary.csv", index=False)

    P = []
    for year in DEV_YEARS:
        base = F[(F.year == year) & (F.config == "A")].set_index("fold")
        for key in ["B", "C", "D"]:
            c = F[(F.year == year) & (F.config == key)].set_index("fold")
            for s in METRICS:
                diff = c[s] - base[s]
                P.append({"year": year, "comparison": f"{key} - A", "metric": s, "mean_diff": round(diff.mean(), 4),
                          "min_diff": round(diff.min(), 4), "max_diff": round(diff.max(), 4),
                          "folds_improved": int((diff > 0).sum()), "n_folds": len(diff),
                          **{f"fold{k}": round(v, 4) for k, v in diff.items()}})
    P = pd.DataFrame(P); P.to_csv(out / "tables" / "paired_differences_vs_A.csv", index=False)

    # selection rule
    passes = {}
    for key in ["B", "C", "D"]:
        ok = {}
        for year in DEV_YEARS:
            ba = P[(P.year == year) & (P.comparison == f"{key} - A") & (P.metric == "balanced_accuracy")].iloc[0]
            ap_ = P[(P.year == year) & (P.comparison == f"{key} - A") & (P.metric == "average_precision")].iloc[0]
            ok[year] = {"mean_ba_gain": float(ba.mean_diff), "folds_improved": int(ba.folds_improved),
                        "mean_ap_diff": float(ap_.mean_diff),
                        "passes": bool(ba.mean_diff >= MIN_MEAN_GAIN and ba.folds_improved >= MIN_FOLDS_IMPROVED and ap_.mean_diff >= 0)}
        passes[key] = {"by_year": ok, "passes": all(v["passes"] for v in ok.values())}
    chosen = next((k for k in SIMPLICITY_ORDER[1:] if passes[k]["passes"]), "A")
    save_json({"rule": f"replace A only if, in BOTH years, mean outer-fold BA gain >= {MIN_MEAN_GAIN}, BA higher in >= "
                       f"{MIN_FOLDS_IMPROVED}/5 folds, and mean AP not lower; if several pass, take the simplest "
                       f"(order {SIMPLICITY_ORDER}); otherwise keep A",
               "candidates": passes, "selected": chosen,
               "note": "Development recommendation only. These are development scores, not test results. "
                       "No model is refrozen and Year 4 is not re-evaluated in this round."},
              out / "tables" / "selection.json")

    # figures: per-fold BA and AP per config, per year
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6))
    for col, year in enumerate(DEV_YEARS):
        prev = F[(F.year == year) & (F.config == "A")].prevalence.mean()
        for row, (s, ttl, ref_) in enumerate([("balanced_accuracy", "balanced accuracy", 0.5),
                                               ("average_precision", "average precision", prev)]):
            ax = axes[row, col]
            for i, key in enumerate(CONFIGS):
                v = F[(F.year == year) & (F.config == key)][s].to_numpy()
                ax.scatter(np.full(len(v), i), v, s=16, color=COLORS[key], alpha=0.5, linewidths=0)
                ax.plot([i - 0.22, i + 0.22], [v.mean()] * 2, color=COLORS[key], lw=2.5)
                if s == "balanced_accuracy":
                    t = F[(F.year == year) & (F.config == key)].train_balanced_accuracy.mean()
                    ax.plot([i - 0.22, i + 0.22], [t] * 2, color=COLORS[key], lw=1.2, ls="--")
            ax.axhline(ref_, ls=":", color="#9a9893", lw=1)
            ax.set_xticks(range(4), ["A LR\nbaseline", "B LR\n+temporal", "C GB\nbaseline", "D GB\n+temporal"], fontsize=8)
            note = " (solid = validation mean, dashed = training mean)" if s == "balanced_accuracy" else f" (dotted = prevalence {prev:.2f})"
            ax.set_title(f"{year}: outer-fold {ttl}{note}", fontsize=8, loc="left"); style(ax)
    fig.suptitle("Development comparison - nested participant-grouped CV, threshold 0.5 (not test results)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(out / "figures" / "comparison_folds.png", dpi=200); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, year in zip(axes, DEV_YEARS):
        for i, key in enumerate(["B", "C", "D"]):
            r = P[(P.year == year) & (P.comparison == f"{key} - A") & (P.metric == "balanced_accuracy")].iloc[0]
            v = [r[f"fold{k}"] for k in range(5)]
            ax.scatter(np.full(5, i), v, s=18, color=COLORS[key], alpha=0.6, linewidths=0)
            ax.plot([i - 0.22, i + 0.22], [np.mean(v)] * 2, color=COLORS[key], lw=2.5)
        ax.axhline(0, color="#52514e", lw=1); ax.axhline(MIN_MEAN_GAIN, color="#9a9893", lw=1, ls=":")
        ax.set_xticks(range(3), ["B - A", "C - A", "D - A"], fontsize=8)
        ax.set_title(f"{year}: paired fold differences in balanced accuracy (dotted = +{MIN_MEAN_GAIN} rule)", fontsize=8, loc="left")
        style(ax)
    fig.tight_layout(); fig.savefig(out / "figures" / "paired_differences.png", dpi=200); plt.close(fig)

    print(S[["year", "config", "train_balanced_accuracy_mean", "balanced_accuracy_mean", "balanced_accuracy_std",
             "average_precision_mean", "roc_auc_mean", "precision_mean", "recall_mean", "predicted_positive_rate_mean"]].to_string(index=False))
    print(P[P.metric.isin(["balanced_accuracy", "average_precision"])][["year", "comparison", "metric", "mean_diff", "min_diff", "max_diff", "folds_improved"]].to_string(index=False))
    print("reference (frozen C=0.01, untuned):", R.groupby("year").balanced_accuracy.agg(["mean", "std"]).round(4).to_dict())
    print("selected:", chosen, json.dumps(passes))


if __name__ == "__main__":
    main()
