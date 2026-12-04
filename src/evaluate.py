"""Steps 7-8 - Score the FROZEN pipelines on held-out test participants (results are exploratory).

Run (from src/):  ../.venv/bin/python evaluate.py --target y_dep_subscale [--feature-set v2_primary]
                  ../.venv/bin/python evaluate.py --target y_phq4_total

Every output is labelled with the feature set's status. All test-set results in this project
are EXPLORATORY (see FEATURE_SETS in build_dataset.py).

No refitting or tuning happens here: models are loaded from outputs/models/, the
threshold is the 0.5 fixed in train.py, and the selected model comes from
reports/runs/<feature_set>/tables/selected_model_<target>.json (CV only).

Uncertainty: participant-level bootstrap (resample test participants with replacement,
keep all of each participant's weeks), because a person's weekly rows are not independent.
"""
from __future__ import annotations

import argparse
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)

from build_dataset import CV_ONLY_SETS, FEATURE_SETS, features_for
from common import load_config, run_dirs
from preprocess import output_feature_names
from split import assign, load_split

MODELS = ["dummy", "logistic_regression", "random_forest"]
LABEL = {"dummy": "Dummy baseline", "logistic_regression": "Logistic regression",
         "random_forest": "Random forest"}
COLOR = {"dummy": "#8a8984", "logistic_regression": "#2a78d6", "random_forest": "#eb6834"}
TARGET_NAME = {"y_dep_subscale": "PHQ-4 depression subscale >= 3",
               "y_phq4_total": "PHQ-4 total > 2 (depression + anxiety)"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
THRESHOLD = 0.5


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def sel_ok(T, t, fs) -> bool:
    """The selected model must come from CV on this same feature set."""
    sel = json.loads((T / f"selected_model_{t}.json").read_text())
    return sel["feature_set"] == fs


def metrics(y, p, thr=THRESHOLD) -> dict:
    yhat = (p >= thr).astype(int)
    two = len(np.unique(y)) == 2
    return {"balanced_accuracy": balanced_accuracy_score(y, yhat),
            "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat, zero_division=0),
            "f1": f1_score(y, yhat, zero_division=0),
            "roc_auc": roc_auc_score(y, p) if two else np.nan,
            "average_precision": average_precision_score(y, p) if two else np.nan,
            "accuracy": float((yhat == y).mean())}


def participant_bootstrap(test: pd.DataFrame, y: np.ndarray, p: np.ndarray, n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    pids = test.pid.unique()
    idx_of = {q: np.where(test.pid.to_numpy() == q)[0] for q in pids}
    keys = ["balanced_accuracy", "roc_auc", "average_precision", "recall", "precision", "f1"]
    draws = {k: [] for k in keys}
    for _ in range(n):
        idx = np.concatenate([idx_of[q] for q in rng.choice(pids, size=len(pids), replace=True)])
        if len(np.unique(y[idx])) < 2:
            continue
        m = metrics(y[idx], p[idx])
        for k in keys:
            draws[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in draws.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="y_dep_subscale", choices=list(TARGET_NAME))
    ap.add_argument("--feature-set", default=None, choices=list(FEATURE_SETS))
    args = ap.parse_args()
    t = args.target
    cfg = load_config(writes="evaluate")
    fs = args.feature_set or cfg["feature_set"]
    if fs in CV_ONLY_SETS:
        raise SystemExit(f"{fs} is a CV-only variant and must not be scored on the Year 2 test set.")
    feats = features_for(fs)
    status = FEATURE_SETS[fs]["status"]
    D = run_dirs(cfg, fs)
    T, F = D["tables"], D["figures"]
    tag = f"{fs}, EXPLORATORY test results"
    df = assign(pd.read_parquet(cfg["outputs_dir"] / f"examples_{cfg['year']}.parquet"), load_split(cfg))
    train, test = df[df.partition == "train"], df[df.partition == "test"].reset_index(drop=True)
    assert not set(train.pid) & set(test.pid), "participant overlap"
    Xte, yte = test[feats], test[t].astype(int).to_numpy()
    assert sel_ok(T, t, fs)
    sel = json.loads((T / f"selected_model_{t}.json").read_text())
    cv = pd.read_csv(T / f"cv_best_{t}.csv").set_index("model")

    pipes = {m: joblib.load(D["models"] / f"{t}__{m}.joblib") for m in MODELS}
    for m in MODELS:
        assert pipes[m].n_features_in_ == len(feats), "model/feature-set mismatch"
    probs = {m: pipes[m].predict_proba(Xte)[:, 1] for m in MODELS}

    rows = []
    for m in MODELS:
        mt = metrics(yte, probs[m])
        ci = participant_bootstrap(test, yte, probs[m], cfg["n_bootstrap"], cfg["random_seed"])
        tn, fp, fn, tp = confusion_matrix(yte, (probs[m] >= THRESHOLD).astype(int), labels=[0, 1]).ravel()
        r = {"feature_set": fs, "test_status": "exploratory", "model": m, "selected_by_cv": m == sel["selected_model"],
             "cv_balanced_accuracy": f"{cv.loc[m, 'cv_balanced_accuracy_mean']:.3f} ± {cv.loc[m, 'cv_balanced_accuracy_std']:.3f}",
             "cv_roc_auc": f"{cv.loc[m, 'cv_roc_auc_mean']:.3f} ± {cv.loc[m, 'cv_roc_auc_std']:.3f}"}
        for k in ["balanced_accuracy", "roc_auc", "average_precision", "precision", "recall", "f1"]:
            r[f"test_{k}"] = round(mt[k], 3)
            if k in ci:
                r[f"test_{k}_95ci"] = f"[{ci[k][0]:.3f}, {ci[k][1]:.3f}]"
        r.update(test_accuracy=round(mt["accuracy"], 3), TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))
        rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(T / f"model_comparison_{t}.csv", index=False)
    counts = {"target": t, "feature_set": fs, "n_features": len(feats), "status": status, "test_examples": len(test), "test_participants": int(test.pid.nunique()),
              "test_positives": int(yte.sum()), "test_prevalence": round(float(yte.mean()), 4),
              "train_examples": len(train), "train_participants": int(train.pid.nunique()),
              "train_prevalence": round(float(train[t].mean()), 4), "threshold": THRESHOLD,
              "n_bootstrap": cfg["n_bootstrap"], "selected_model": sel["selected_model"]}
    (T / f"test_counts_{t}.json").write_text(json.dumps(counts, indent=2))

    # ---- figures ----
    prev = yte.mean()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for m in MODELS:
        fpr, tpr, _ = roc_curve(yte, probs[m])
        axes[0].plot(fpr, tpr, color=COLOR[m], lw=2, label=f"{LABEL[m]} (AUC {roc_auc_score(yte, probs[m]):.2f})")
        pr, rc, _ = precision_recall_curve(yte, probs[m])
        axes[1].plot(rc, pr, color=COLOR[m], lw=2,
                     label=f"{LABEL[m]} (AP {average_precision_score(yte, probs[m]):.2f})")
    axes[0].plot([0, 1], [0, 1], ls="--", color=INK2, lw=1)
    axes[1].axhline(prev, ls="--", color=INK2, lw=1)
    axes[1].text(0.99, prev + 0.015, f"prevalence {prev:.2f}", ha="right", color=INK2, fontsize=8)
    for ax, (xl, yl, ttl) in zip(axes, [("False positive rate", "True positive rate", "ROC curve"),
                                         ("Recall", "Precision", "Precision-recall curve")]):
        style(ax); ax.set_xlabel(xl, color=INK2); ax.set_ylabel(yl, color=INK2)
        ax.set_title(ttl, color=INK, fontsize=11, loc="left"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.legend(frameon=False, fontsize=8, loc="lower right" if ttl == "ROC curve" else "upper right")
    fig.suptitle(f"Held-out test participants (n={counts['test_participants']}) - {TARGET_NAME[t]}\n[{tag}]",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(F / f"roc_pr_{t}.png", dpi=200); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, m in zip(axes, MODELS):
        cm = confusion_matrix(yte, (probs[m] >= THRESHOLD).astype(int), labels=[0, 1])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.sum())
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v}", ha="center", va="center", fontsize=12,
                    color="white" if v > cm.sum() * 0.5 else INK)
        ax.set_xticks([0, 1], ["Pred. not elevated", "Pred. elevated"], fontsize=8, color=INK2)
        ax.set_yticks([0, 1], ["Not elevated", "Elevated"], fontsize=8, color=INK2)
        ttl = LABEL[m] + ("  (selected by CV)" if m == sel["selected_model"] else "")
        ax.set_title(ttl, fontsize=10, color=INK, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(f"Confusion matrices at threshold 0.5 - test set, {TARGET_NAME[t]}  [{tag}]", color=INK,
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(F / f"confusion_matrices_{t}.png", dpi=200); plt.close(fig)

    # CV vs test balanced accuracy
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    xs = np.arange(len(MODELS)); w = 0.36
    cvm = [cv.loc[m, "cv_balanced_accuracy_mean"] for m in MODELS]
    cvs = [cv.loc[m, "cv_balanced_accuracy_std"] for m in MODELS]
    te = [res.set_index("model").loc[m, "test_balanced_accuracy"] for m in MODELS]
    ci = [participant_bootstrap(test, yte, probs[m], cfg["n_bootstrap"], cfg["random_seed"])["balanced_accuracy"]
          for m in MODELS]
    ax.bar(xs - w / 2, cvm, w - 0.03, yerr=cvs, color="#9ec5f0", label="CV mean ± SD (training participants)",
           capsize=3, error_kw={"ecolor": INK2, "lw": 1})
    ax.bar(xs + w / 2, te, w - 0.03, yerr=[[a - c[0] for a, c in zip(te, ci)], [c[1] - a for a, c in zip(te, ci)]],
           color="#2a78d6", label="Held-out test (95% participant bootstrap CI)", capsize=3,
           error_kw={"ecolor": INK2, "lw": 1})
    ax.axhline(0.5, ls="--", color=INK2, lw=1)
    ax.set_xticks(xs, [LABEL[m] for m in MODELS], fontsize=9)
    ax.set_ylim(0.3, 0.8); ax.set_ylabel("Balanced accuracy", color=INK2)
    style(ax); ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title(f"{TARGET_NAME[t]}\n[{tag}]", fontsize=9, color=INK, loc="left")
    fig.tight_layout(); fig.savefig(F / f"cv_vs_test_{t}.png", dpi=200); plt.close(fig)

    # ---- interpretation ----
    # univariate standardized mean difference, TRAINING participants only
    uni = pd.DataFrame([{"feature": f, "std_mean_diff_elevated_minus_not": round(
        (train.loc[train[t] == 1, f].mean() - train.loc[train[t] == 0, f].mean()) / train[f].std(), 3)}
        for f in feats]).sort_values("std_mean_diff_elevated_minus_not", key=abs, ascending=False)
    uni.to_csv(T / f"univariate_differences_train_{t}.csv", index=False)
    lr = pipes["logistic_regression"]
    names = output_feature_names(lr, feats)
    coef = pd.DataFrame({"feature": names, "coef_per_1sd": lr.named_steps["clf"].coef_[0]})
    coef["odds_ratio_per_1sd"] = np.exp(coef.coef_per_1sd)
    coef = coef.reindex(coef.coef_per_1sd.abs().sort_values(ascending=False).index)
    coef.round(4).to_csv(T / f"lr_coefficients_{t}.csv", index=False)

    rf = pipes["random_forest"]
    pi = permutation_importance(rf, Xte, yte, scoring="roc_auc", n_repeats=30,
                                random_state=cfg["random_seed"], n_jobs=cfg["n_jobs"])
    imp = (pd.DataFrame({"feature": feats, "auc_drop_mean": pi.importances_mean,
                         "auc_drop_std": pi.importances_std})
           .sort_values("auc_drop_mean", ascending=False))
    imp.round(4).to_csv(T / f"rf_permutation_importance_{t}.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    top = coef.head(12).iloc[::-1]
    axes[0].barh(top.feature, top.coef_per_1sd, color=["#2a78d6" if v > 0 else "#eb6834" for v in top.coef_per_1sd])
    axes[0].axvline(0, color=INK2, lw=0.8)
    axes[0].set_title("Logistic regression: coefficient per 1 SD\n(blue = higher odds of elevated, orange = lower)",
                      fontsize=9, color=INK, loc="left")
    topi = imp.head(12).iloc[::-1]
    axes[1].barh(topi.feature, topi.auc_drop_mean, xerr=topi.auc_drop_std, color="#9ec5f0",
                 error_kw={"ecolor": INK2, "lw": 1})
    axes[1].axvline(0, color=INK2, lw=0.8)
    axes[1].set_title("Random forest: permutation importance on test (exploratory)\n(drop in ROC-AUC when shuffled; ± SD over repeats)",
                      fontsize=9, color=INK, loc="left")
    for ax in axes:
        style(ax); ax.grid(axis="y", visible=False); ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout(); fig.savefig(F / f"feature_patterns_{t}.png", dpi=200); plt.close(fig)

    print(json.dumps(counts))
    print(res[["model", "selected_by_cv", "cv_balanced_accuracy", "test_balanced_accuracy",
               "test_balanced_accuracy_95ci", "test_roc_auc", "test_roc_auc_95ci",
               "test_average_precision", "test_precision", "test_recall", "test_f1",
               "test_accuracy", "TN", "FP", "FN", "TP"]].to_string(index=False))


if __name__ == "__main__":
    main()
