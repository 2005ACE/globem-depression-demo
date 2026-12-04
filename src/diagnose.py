"""Step 1 of the improvement round: training-only diagnostics (no Year 4, no Year 2 test rows).

Run (from src/):  ../.venv/bin/python -W ignore diagnose.py
Outputs (aggregate only): reports/runs/improvement/diagnostics/{tables,figures}
All scores here are DEVELOPMENT scores on development participants, not test results.
"""
from __future__ import annotations

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score

from build_dataset import build
from common import load_config
from dev_common import DEV_YEARS, TARGET, fold_indices, fold_summary
from improve_models import BASELINE_FEATURES, TEMPORAL_FEATURES, make_hgb, make_lr
from temporal_features import CANDIDATES, NEW_FEATURES, REDUNDANCY_LIMIT, with_temporal

warnings.filterwarnings("ignore")
LR_C_PATH = [0.001, 0.01, 0.1, 1, 10, 100]
HGB_PROBE = {"clf__max_depth": 3, "clf__max_iter": 300, "clf__min_samples_leaf": 20}
FRACTIONS = [0.25, 0.5, 0.75, 1.0]
REPEATS = 5
COLORS = {"INS-W_2": "#2a78d6", "INS-W_3": "#eb6834"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e4e3df", lw=0.6); ax.set_axisbelow(True)


def fit_score(est, X, y, tr, va):
    est.fit(X.iloc[tr], y[tr])
    ptr, pva = est.predict_proba(X.iloc[tr])[:, 1], est.predict_proba(X.iloc[va])[:, 1]
    return {"train_ba": balanced_accuracy_score(y[tr], ptr >= 0.5),
            "val_ba": balanced_accuracy_score(y[va], pva >= 0.5),
            "val_ap": average_precision_score(y[va], pva), "val_auc": roc_auc_score(y[va], pva),
            "val_pred_pos_rate": float((pva >= 0.5).mean()), "val_prevalence": float(y[va].mean())}


def alignment_checks(cfg, year, d):
    rows = []
    gap = (d.survey_date - d.cutoff_date).dt.days
    rows.append({"check": "cutoff = survey date - 1 day for every example", "result": bool((gap == 1).all())})
    rows.append({"check": "(participant, survey date) pairs unique", "result": bool(~d.duplicated(["pid", "survey_date"]).any())})
    both = d[["steps_daily_mean", "_check_steps_mean"]].dropna()
    rows.append({"check": "provided steps 14dhist at cutoff == mean of daily steps over [survey-14, survey-1] (share of rows)",
                 "result": round(float((np.abs(both.iloc[:, 0] - both.iloc[:, 1]) < 1e-6).mean()), 4)})
    # rebuild examples from raw files with the unchanged builder; compare to the saved examples
    fresh, _ = build(cfg, year)
    m = d[["example_id"] + BASELINE_FEATURES + [TARGET]].merge(
        fresh[["example_id"] + BASELINE_FEATURES + [TARGET]], on="example_id", suffixes=("", "_new"))
    same = all(np.allclose(m[c].to_numpy(float), m[c + "_new"].to_numpy(float), equal_nan=True)
               for c in BASELINE_FEATURES + [TARGET])
    rows.append({"check": "rebuilt examples identical to saved examples (features and label)",
                 "result": bool(same and len(m) == len(d))})
    return pd.DataFrame(rows).assign(year=year)


def class_balance(d, year):
    per = d.groupby("pid")[TARGET].agg(["mean", "size"])
    y = d[TARGET].to_numpy(float)
    between = ((d.groupby("pid")[TARGET].transform("mean") - y.mean()) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return {"year": year, "examples": len(d), "participants": d.pid.nunique(),
            "prevalence": round(y.mean(), 4), "surveys_per_participant_median": float(per["size"].median()),
            "participants_never_elevated": int((per["mean"] == 0).sum()),
            "participants_always_elevated": int((per["mean"] == 1).sum()),
            "participants_sometimes_elevated": int(((per["mean"] > 0) & (per["mean"] < 1)).sum()),
            "share_of_label_variance_between_participants": round(float(between), 3)}


def main():
    cfg = load_config(writes="diagnose")
    out = cfg["reports_dir"] / "runs" / "improvement" / "diagnostics"
    (out / "tables").mkdir(parents=True, exist_ok=True); (out / "figures").mkdir(exist_ok=True)
    data = {y: with_temporal(cfg, y) for y in DEV_YEARS}

    # --- unsupervised candidate screening (no labels used) ---
    rhos = {y: d[BASELINE_FEATURES + list(CANDIDATES)].corr(method="spearman") for y, d in data.items()}
    kept, screen = [], []
    for c in CANDIDATES:
        ref = BASELINE_FEATURES + kept
        worst = {y: r.loc[c, ref].abs().idxmax() for y, r in rhos.items()}
        vals = {y: float(rhos[y].loc[c, worst[y]]) for y in rhos}
        ok = all(abs(v) < REDUNDANCY_LIMIT for v in vals.values())
        if ok:
            kept.append(c)
        screen.append({"candidate": c, **{f"most_similar_{y}": worst[y] for y in rhos},
                       **{f"spearman_{y}": round(v, 3) for y, v in vals.items()}, "kept": ok})
    assert kept == list(NEW_FEATURES), f"screening result {kept} != NEW_FEATURES"

    provided = []
    align, balance, folds, miss, redund, univ, cpath, lcurve, ppr = [], [], [], [], [], [], [], [], []
    for year, d in data.items():
        align.append(alignment_checks(cfg, year, d))
        balance.append(class_balance(d, year))
        folds.append(fold_summary(d, year))
        ALL = BASELINE_FEATURES + list(CANDIDATES)
        X, y = d[ALL], d[TARGET].astype(int).to_numpy()
        miss.append(X.isna().mean().rename(year))
        # redundancy (Spearman, pairwise complete)
        rho = X.corr(method="spearman")
        for i, a in enumerate(ALL):
            for b in ALL[i + 1:]:
                if abs(rho.loc[a, b]) >= 0.8:
                    redund.append({"year": year, "feature_a": a, "feature_b": b, "spearman": round(rho.loc[a, b], 3)})
        # univariate discrimination (descriptive; observed values only)
        for c in ALL:
            ok = X[c].notna().to_numpy()
            auc = roc_auc_score(y[ok], X[c].to_numpy()[ok]) if len(np.unique(y[ok])) == 2 else np.nan
            univ.append({"year": year, "feature": c, "group": "kept new" if c in NEW_FEATURES else ("screened out" if c in CANDIDATES else "baseline"),
                         "auc": round(auc, 3), "abs_auc_minus_half": round(abs(auc - 0.5), 3),
                         "observed_share": round(ok.mean(), 3)})
        # where are the provided Fitbit 14dhist summaries missing? (by survey number)
        week = ((d.survey_date - d.groupby("pid").survey_date.transform("min")).dt.days // 7).clip(upper=3)
        for c in ["steps_daily_mean", "sleep_asleep_min_per_night", "sleep_asleep_min_daily_std"]:
            g = d[c].isna().groupby(week).agg(["mean", "size"])
            for w, r in g.iterrows():
                provided.append({"year": year, "feature": c, "weeks_since_first_survey": f"{w}" if w < 3 else "3+",
                                 "examples": int(r["size"]), "missing_share": round(r["mean"], 3)})
        fidx = fold_indices(d)
        Xb = d[BASELINE_FEATURES]
        # train-vs-validation across regularization strength (baseline LR, balanced)
        for C in LR_C_PATH:
            for k, (tr, va) in enumerate(fidx):
                r = fit_score(make_lr(cfg["max_feature_missing"], clf__C=C, clf__class_weight="balanced"), Xb, y, tr, va)
                cpath.append({"year": year, "model": "logistic_regression", "C": C, "fold": k, **r})
        for k, (tr, va) in enumerate(fidx):
            r = fit_score(make_hgb(cfg["max_feature_missing"], **HGB_PROBE), Xb, y, tr, va)
            cpath.append({"year": year, "model": "hgb_probe(depth3,300it,leaf20)", "C": np.nan, "fold": k, **r})
        # predicted-positive rate of the frozen baseline spec (C=0.01, balanced) per fold
        for k, (tr, va) in enumerate(fidx):
            r = fit_score(make_lr(cfg["max_feature_missing"], clf__C=0.01, clf__class_weight="balanced"), Xb, y, tr, va)
            ppr.append({"year": year, "fold": k, "prevalence": round(r["val_prevalence"], 4),
                        "predicted_positive_rate": round(r["val_pred_pos_rate"], 4), "val_ba": round(r["val_ba"], 4)})
        # learning curves: subsets of TRAINING PARTICIPANTS (all their weeks kept together)
        rng = np.random.default_rng(cfg["random_seed"])
        for k, (tr, va) in enumerate(fidx):
            tr_pids = d.pid.iloc[tr].unique()
            for frac in FRACTIONS:
                for rep in range(REPEATS if frac < 1 else 1):
                    keep = set(rng.choice(tr_pids, size=max(2, int(round(frac * len(tr_pids)))), replace=False))
                    sub = tr[d.pid.iloc[tr].isin(keep).to_numpy()]
                    if len(np.unique(y[sub])) < 2:
                        continue
                    for name, est in [("logistic_regression C=0.01", make_lr(cfg["max_feature_missing"], clf__C=0.01, clf__class_weight="balanced")),
                                      ("hgb_probe", make_hgb(cfg["max_feature_missing"], **HGB_PROBE))]:
                        r = fit_score(est, Xb, y, sub, va)
                        lcurve.append({"year": year, "model": name, "fold": k, "fraction": frac, "repeat": rep,
                                       "n_train_participants": len(keep), **r})
        print(year, "done")

    T = out / "tables"
    pd.DataFrame(screen).to_csv(T / "candidate_screening.csv", index=False)
    pd.DataFrame(provided).to_csv(T / "provided_summary_missingness_by_survey_week.csv", index=False)
    pd.concat(align).to_csv(T / "alignment_checks.csv", index=False)
    pd.DataFrame(balance).to_csv(T / "class_balance.csv", index=False)
    pd.concat(folds).to_csv(T / "dev_folds.csv", index=False)
    pd.concat(miss, axis=1).round(3).rename_axis("feature").reset_index().to_csv(T / "missingness.csv", index=False)
    pd.DataFrame(redund).to_csv(T / "redundant_pairs.csv", index=False)
    U = pd.DataFrame(univ); U.to_csv(T / "univariate_auc.csv", index=False)
    CP = pd.DataFrame(cpath); CP.round(4).to_csv(T / "train_vs_validation_folds.csv", index=False)
    cps = CP.groupby(["year", "model", "C"], dropna=False)[["train_ba", "val_ba", "val_ap", "val_auc", "val_pred_pos_rate"]].agg(["mean", "std"]).round(4)
    cps.columns = ["_".join(c) for c in cps.columns]; cps.reset_index().to_csv(T / "train_vs_validation.csv", index=False)
    pd.DataFrame(ppr).to_csv(T / "predicted_positive_rate.csv", index=False)
    LC = pd.DataFrame(lcurve); LC.round(4).to_csv(T / "learning_curve_runs.csv", index=False)
    lcs = LC.groupby(["year", "model", "fraction"])[["n_train_participants", "train_ba", "val_ba", "val_ap"]].mean().round(4)
    lcs.reset_index().to_csv(T / "learning_curve.csv", index=False)

    # figure 1: learning curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, year in zip(axes, DEV_YEARS):
        for name, ls in [("logistic_regression C=0.01", "-"), ("hgb_probe", "--")]:
            g = lcs.loc[(year, name)]
            ax.plot(g.n_train_participants, g.train_ba, ls, marker="o", ms=4, lw=2, color="#52514e",
                    label=f"{'LR' if 'log' in name else 'GB probe'} training")
            ax.plot(g.n_train_participants, g.val_ba, ls, marker="o", ms=4, lw=2, color=COLORS[year],
                    label=f"{'LR' if 'log' in name else 'GB probe'} validation")
        ax.axhline(0.5, color="#9a9893", lw=1, ls=":")
        ax.set_title(f"{year}: balanced accuracy vs training participants", fontsize=9, loc="left")
        ax.set_xlabel("training participants (all their weeks kept together)", fontsize=8)
        style(ax)
    axes[0].set_ylabel("balanced accuracy (mean over folds)", fontsize=8)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(out / "figures" / "learning_curves.png", dpi=200); plt.close(fig)

    # figure 2: train vs validation across C (LR)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, year in zip(axes, DEV_YEARS):
        g = cps.loc[(year, "logistic_regression")].reset_index()
        ax.plot(g.C, g.train_ba_mean, marker="o", ms=4, lw=2, color="#52514e", label="training")
        ax.plot(g.C, g.val_ba_mean, marker="o", ms=4, lw=2, color=COLORS[year], label="grouped validation")
        ax.fill_between(g.C, g.val_ba_mean - g.val_ba_std, g.val_ba_mean + g.val_ba_std, color=COLORS[year], alpha=0.15, lw=0)
        ax.set_xscale("log"); ax.axhline(0.5, color="#9a9893", lw=1, ls=":")
        ax.set_title(f"{year}: logistic regression (balanced), baseline features", fontsize=9, loc="left")
        ax.set_xlabel("C (larger = weaker regularization)", fontsize=8); style(ax)
    axes[0].set_ylabel("balanced accuracy", fontsize=8); axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(out / "figures" / "train_vs_validation_C.png", dpi=200); plt.close(fig)

    print(pd.DataFrame(screen).to_string(index=False))
    print(pd.concat(align).to_string(index=False))
    print(pd.DataFrame(balance).T.to_string())
    print(cps.to_string())
    print(lcs.to_string())
    print(pd.DataFrame(redund).to_string(index=False))
    print(U.sort_values("abs_auc_minus_half", ascending=False).groupby("year").head(8).to_string(index=False))
    print(pd.DataFrame(ppr).to_string(index=False))


if __name__ == "__main__":
    main()
