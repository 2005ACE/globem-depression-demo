"""Location comparison by participant-grouped CV on TRAINING participants only.

Run (from src/):  ../.venv/bin/python -W ignore cv_compare.py

Implements docs/location_cv_plan.md exactly: variants A-D, the unchanged LR/RF grids, the
existing 5 CV folds, target = depression sub-scale. Test-partition rows are dropped before
anything else and an assertion guarantees none are present. Nothing is scored on the test set.
Outputs (aggregate): reports/runs/location_cv/
"""
from __future__ import annotations

import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV

from build_dataset import CV_ONLY_SETS, FEATURE_SETS, features_for
from common import load_config, save_json
from split import assign, load_split
from train import SCORING, cv_splits, model_specs

warnings.filterwarnings("ignore")
TARGET = "y_dep_subscale"
MODELS = ["logistic_regression", "random_forest"]
REPORT = ["balanced_accuracy", "average_precision", "precision", "recall", "roc_auc"]
PAIRS = [("B_sleep_activity_location", "A_sleep_activity"), ("D_v2_primary_location", "C_v2_primary")]
TIE = 0.01


def main():
    cfg = load_config(writes="cv_compare")
    out = cfg["reports_dir"] / "runs" / "location_cv"
    (out / "tables").mkdir(parents=True, exist_ok=True); (out / "figures").mkdir(exist_ok=True)
    df = assign(pd.read_parquet(cfg["outputs_dir"] / f"examples_{cfg['year']}.parquet"), load_split(cfg))
    train = df[df.partition == "train"].reset_index(drop=True)
    del df  # test rows are not kept in memory beyond this point
    assert (train.partition == "train").all()
    if cfg.get("expected_counts", True):   # real GLOBEM data (disabled for synthetic smoke data)
        assert len(train) == 1345 and train.pid.nunique() == 168
    folds = cv_splits(train)
    y = train[TARGET].astype(int)
    specs = model_specs(cfg)

    summary, fold_rows, grid_rows = [], [], []
    for fs in CV_ONLY_SETS:
        feats = features_for(fs)
        for m in MODELS:
            pipe, grid = specs[m]
            gs = GridSearchCV(pipe, grid, scoring=SCORING, refit="balanced_accuracy", cv=folds,
                              n_jobs=cfg["n_jobs"], error_score="raise").fit(train[feats], y)
            res = pd.DataFrame(gs.cv_results_); b = gs.best_index_
            row = {"variant": fs, "model": m, "n_features": len(feats),
                   "best_params": json.dumps({k.replace("clf__", ""): v for k, v in gs.best_params_.items()})}
            for s in REPORT:
                row[f"cv_{s}_mean"] = round(res.loc[b, f"mean_test_{s}"], 4)
                row[f"cv_{s}_std"] = round(res.loc[b, f"std_test_{s}"], 4)
            summary.append(row)
            for k in range(len(folds)):
                fold_rows.append({"variant": fs, "model": m, "fold": k,
                                  **{s: res.loc[b, f"split{k}_test_{s}"] for s in REPORT}})
            g = res[["params"] + [f"mean_test_{s}" for s in REPORT]].copy()
            g.insert(0, "model", m); g.insert(0, "variant", fs)
            grid_rows.append(g)
            print(f"{fs:28s} {m:20s} BA={row['cv_balanced_accuracy_mean']:.3f}±{row['cv_balanced_accuracy_std']:.3f} "
                  f"AP={row['cv_average_precision_mean']:.3f} P={row['cv_precision_mean']:.3f} "
                  f"R={row['cv_recall_mean']:.3f} {row['best_params']}")

    S, Fd = pd.DataFrame(summary), pd.DataFrame(fold_rows)
    S.to_csv(out / "tables" / "cv_compare_summary.csv", index=False)
    Fd.round(4).to_csv(out / "tables" / "cv_compare_folds.csv", index=False)
    pd.concat(grid_rows).to_csv(out / "tables" / "cv_compare_grid.csv", index=False)

    # paired fold differences (identical folds)
    pr = []
    for with_loc, base in PAIRS:
        for m in MODELS:
            a = Fd[(Fd.variant == base) & (Fd.model == m)].set_index("fold")
            b = Fd[(Fd.variant == with_loc) & (Fd.model == m)].set_index("fold")
            for s in ["balanced_accuracy", "average_precision", "precision", "recall"]:
                d = b[s] - a[s]
                pr.append({"comparison": f"{with_loc} - {base}", "model": m, "metric": s,
                           "mean_diff": round(d.mean(), 4), "min_diff": round(d.min(), 4),
                           "max_diff": round(d.max(), 4), "folds_improved": int((d > 0).sum()), "n_folds": len(d)})
    P = pd.DataFrame(pr); P.to_csv(out / "tables" / "cv_compare_paired_differences.csv", index=False)

    # selection rule (docs/location_cv_plan.md): best mean BA; within TIE prefer fewer features, then LR
    best = S.cv_balanced_accuracy_mean.max()
    cand = S[S.cv_balanced_accuracy_mean >= best - TIE].copy()
    cand["is_lr"] = cand.model == "logistic_regression"
    chosen = cand.sort_values(["n_features", "is_lr", "cv_balanced_accuracy_mean"],
                              ascending=[True, False, False]).iloc[0]
    sel = {"rule": f"highest mean CV balanced accuracy; within {TIE} prefer fewer features, then logistic regression",
           "best_mean_ba": float(best), "candidates_within_tie": cand[["variant", "model", "n_features",
                                                                       "cv_balanced_accuracy_mean"]].to_dict("records"),
           "selected_variant": chosen.variant, "selected_model": chosen.model,
           "selected_params": json.loads(chosen.best_params), "n_features": int(chosen.n_features),
           "features": features_for(chosen.variant),
           "selected_cv": {s: [float(chosen[f"cv_{s}_mean"]), float(chosen[f"cv_{s}_std"])] for s in REPORT},
           "caveat": "Best of 8 (variant, model) combinations; its CV score is optimistic (selection bias)."}
    save_json(sel, out / "tables" / "selection.json")

    # figure: per-fold BA and AP for each variant/model
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    color = {"logistic_regression": "#2a78d6", "random_forest": "#eb6834"}
    for ax, s, ttl in zip(axes, ["balanced_accuracy", "average_precision"], ["Balanced accuracy", "Average precision"]):
        for j, m in enumerate(MODELS):
            for i, fs in enumerate(CV_ONLY_SETS):
                v = Fd[(Fd.variant == fs) & (Fd.model == m)][s].to_numpy()
                x = i + (j - 0.5) * 0.3
                ax.scatter(np.full(len(v), x), v, s=14, color=color[m], alpha=0.45, linewidths=0)
                ax.plot([x - 0.1, x + 0.1], [v.mean()] * 2, color=color[m], lw=2.5,
                        label=m.replace("_", " ") if i == 0 else None)
        ref = 0.5 if s == "balanced_accuracy" else y.mean()
        ax.axhline(ref, ls="--", color="#52514e", lw=1)
        ax.set_xticks(range(len(CV_ONLY_SETS)), ["A sleep+activity", "B A+location", "C v2 (A+screen)", "D C+location"], fontsize=8)
        ax.set_title(f"{ttl} (5 CV folds; bar = mean; dashed = chance)", fontsize=9, loc="left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#e4e3df", lw=0.6); ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Location comparison - training participants only (no test data)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(out / "figures" / "cv_compare_folds.png", dpi=200); plt.close(fig)

    print("\npaired differences (with location - without):")
    print(P[P.metric.isin(["balanced_accuracy", "average_precision"])].to_string(index=False))
    print("\nselected:", chosen.variant, chosen.model, chosen.best_params, "| within tie:",
          [(r["variant"], r["model"]) for r in sel["candidates_within_tie"]])


if __name__ == "__main__":
    main()
