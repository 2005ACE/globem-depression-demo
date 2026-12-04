"""Presentation/report figures, built ONLY from saved aggregate result files (no data, no models).

    .venv/bin/python tools/make_report_figures.py

Writes PNG (300 dpi) and PDF versions to reports/figures_final/. Each figure shows a single
evaluation setting, named in its title:
  fig1_timeline              study design: development -> freeze on Years 2-3 -> Year 4 once
  fig2_year4_confusion       frozen Year 4 evaluation, primary label (counts)
  fig3_year4_balanced_acc    frozen Year 4 evaluation: LR vs dummy, 95% participant-bootstrap CI
  fig4_model_comparison      nested grouped CV (development), corrected run, configs A-D, per year
  fig5_train_vs_validation   same nested CV: outer-training vs outer-validation balanced accuracy
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures_final"
CY = ROOT / "reports" / "runs" / "cross_year" / "cross_year_results.csv"
NESTED = ROOT / "reports" / "runs" / "improvement" / "comparison_in_fold_screening" / "tables" / "folds.csv"

INK, MUTED, GRID = "#1f1e1c", "#6b6964", "#e4e3df"
CFG_COLOR = {"A": "#52514e", "B": "#2a78d6", "C": "#eb6834", "D": "#1b9e77"}
CFG_LABEL = {"A": "A  LR\nbaseline (21)", "B": "B  LR\n+ temporal", "C": "C  Gradient\nboosting (21)", "D": "D  Gradient\nboosting + temporal"}
YEAR_LABEL = {"INS-W_2": "Year 2 (168 training participants)", "INS-W_3": "Year 3 (133 participants)"}

plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "xtick.labelsize": 11,
                     "ytick.labelsize": 11, "legend.fontsize": 11, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "font.family": "DejaVu Sans"})


def style(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8); ax.set_axisbelow(True)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def ci(s):
    lo, hi = json.loads(s)
    return lo, hi


def fig1_timeline():
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 5.6); ax.axis("off")

    def box(x, y, w, h, text, fc, ec, bold=False, size=11):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.5))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
                fontweight="bold" if bold else "normal", linespacing=1.35)

    for x, t in [(0.2, "Year 2 cohort"), (4.2, "Year 3 cohort"), (8.2, "Year 4 cohort")]:
        ax.text(x + 1.8, 5.35, t, ha="center", fontsize=12.5, fontweight="bold", color=INK)
    # development stage
    ax.text(0.2, 4.75, "1  Development (model and feature choices)", fontsize=12, color="#2a78d6", fontweight="bold")
    box(0.2, 3.25, 3.6, 1.3, "168 training participants\n5 participant-grouped CV folds\n(model selection; location and\nimprovement experiments)", "#eaf2fc", "#2a78d6", size=10.5)
    box(4.2, 3.25, 3.6, 1.3, "133 participants\n5 participant-grouped folds\n(improvement experiments only;\nvalidated separately)", "#eaf2fc", "#2a78d6", size=10.5)
    box(0.2, 1.95, 3.6, 0.95, "43 held-out participants\nExploratory test (inspected twice)", "#f3f2ef", MUTED, size=10.5)
    # freeze stage
    ax.text(0.2, 1.45, "2  Freeze: refit the selected pipeline on ALL eligible Year 2 + Year 3 examples", fontsize=12,
            color=INK, fontweight="bold")
    box(0.2, 0.2, 7.6, 1.0, "Logistic regression, C = 0.01, balanced; 21 features; threshold 0.5\n"
        "2,565 examples (1,688 + 877); model files hashed (SHA-256); no re-tuning", "#ffffff", INK, size=10.5)
    # evaluate stage
    ax.text(8.2, 4.75, "3  Evaluate once", fontsize=12, color="#eb6834", fontweight="bold")
    box(8.2, 1.95, 3.6, 2.6, "Frozen Year 4 evaluation\n1,616 examples\n190 participants\n18.1% elevated\n\n"
        "~58% may be returning\nparticipants (not linkable)", "#fdf0ea", "#eb6834", size=10.5)
    ax.annotate("", xy=(8.15, 0.7), xytext=(7.85, 0.7), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6))
    ax.annotate("", xy=(10.0, 1.9), xytext=(10.0, 0.75), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6))
    ax.plot([7.85, 10.0], [0.7, 0.7], color=INK, lw=1.6)
    ax.text(10.15, 1.2, "run once,\nresults fixed", fontsize=10, color=MUTED, va="center")
    ax.text(0.2, -0.15, "GLOBEM studies ran one 10-week spring quarter per year, 2018-2021 (Xu et al., 2022). "
            "Development used no Year 4 data.", fontsize=9.5, color=MUTED, va="top")
    save(fig, "fig1_timeline")


def fig2_confusion():
    r = pd.read_csv(CY).query("target == 'y_dep_subscale' and model == 'logistic_regression'").iloc[0]
    m = np.array([[r.TN, r.FP], [r.FN, r.TP]])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    shade = np.array([["#eaf2fc", "#fdf0ea"], ["#fdf0ea", "#eaf2fc"]])
    for i in range(2):
        for j in range(2):
            ax.add_patch(plt.Rectangle((j, 1 - i), 1, 1, fc=shade[i, j], ec="white", lw=3))
            ax.text(j + 0.5, 1 - i + 0.58, f"{m[i, j]:,}", ha="center", va="center", fontsize=22, fontweight="bold", color=INK)
            ax.text(j + 0.5, 1 - i + 0.32, f"{m[i, j] / m[i].sum():.0%} of row", ha="center", va="center", fontsize=11, color=MUTED)
    ax.set_xlim(0, 2); ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5], ["Predicted\nnot elevated", "Predicted\nelevated"])
    ax.set_yticks([1.5, 0.5], [f"Actual not elevated\n(n = {m[0].sum():,})", f"Actual elevated\n(n = {m[1].sum():,})"])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Frozen Year 4 evaluation (run once): confusion matrix\n"
                 f"logistic regression, threshold 0.5; {int(r.examples):,} examples, {int(r.participants)} participants",
                 fontsize=12, loc="left")
    fig.text(0.01, -0.02, f"Precision {r.precision:.3f} (about 1 in 4 flags correct); recall {r.recall:.3f}. "
             "Source: reports/runs/cross_year/cross_year_results.csv", fontsize=9.5, color=MUTED)
    save(fig, "fig2_year4_confusion")


def fig3_ba():
    d = pd.read_csv(CY)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
    for ax, target, title in zip(axes, ["y_dep_subscale", "y_phq4_total"],
                                 ["Primary label: PHQ-4 depression items", "Secondary label: full PHQ-4 > 2"]):
        rows = d[d.target == target].set_index("model")
        for yi, (model, label, color) in enumerate([("dummy", "Dummy\n(prior)", MUTED), ("logistic_regression", "Frozen logistic\nregression", "#2a78d6")]):
            r = rows.loc[model]
            lo, hi = ci(r.balanced_accuracy_95ci.replace("[", "[").replace("]", "]"))
            ax.errorbar(r.balanced_accuracy, yi, xerr=[[r.balanced_accuracy - lo], [hi - r.balanced_accuracy]],
                        fmt="o", ms=9, color=color, ecolor=color, elinewidth=2.5, capsize=6)
            txt = f"{r.balanced_accuracy:.3f}" + (f"  [{lo:.3f}, {hi:.3f}]" if hi > lo else "  (no variation)")
            ax.text(r.balanced_accuracy, yi + 0.22, txt, ha="center", fontsize=11, color=INK)
            ax.set_yticks([0, 1], ["Dummy\n(prior)", "Frozen logistic\nregression"])
        ax.axvline(0.5, color=MUTED, ls=":", lw=1.2)
        ax.set_ylim(-0.6, 1.7); ax.set_xlim(0.45, 0.65); ax.set_xticks([0.45, 0.50, 0.55, 0.60, 0.65])
        ax.set_title(title, fontsize=12, loc="left"); ax.set_xlabel("balanced accuracy (0.5 = chance)")
        style(ax, "x")
    fig.suptitle("Frozen Year 4 evaluation (run once): balanced accuracy with 95% participant-bootstrap CI",
                 x=0.01, ha="left", fontsize=13)
    fig.text(0.01, -0.03, "1,000 resamples of Year 4 participants. Up to ~58% of Year 4 participants may also have been in "
             "Years 2-3 (training). Source: reports/runs/cross_year/cross_year_results.csv", fontsize=9.5, color=MUTED)
    fig.tight_layout()
    save(fig, "fig3_year4_balanced_accuracy")


def _nested():
    return pd.read_csv(NESTED)


def fig4_models():
    F = _nested()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, year in zip(axes, ["INS-W_2", "INS-W_3"]):
        for i, k in enumerate("ABCD"):
            v = F[(F.year == year) & (F.config == k)].balanced_accuracy.to_numpy()
            ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=36, color=CFG_COLOR[k],
                       alpha=0.55, linewidths=0, zorder=3)
            ax.plot([i - 0.28, i + 0.28], [v.mean()] * 2, color=CFG_COLOR[k], lw=3.5, zorder=4)
            ax.text(i + 0.31, v.mean(), f"{v.mean():.3f}", ha="left", va="center", fontsize=10.5, color=INK, zorder=5,
                    bbox=dict(fc="white", ec="none", pad=0.5))
        ax.axhline(0.5, color=MUTED, ls=":", lw=1.2)
        ax.set_xticks(range(4), [CFG_LABEL[k] for k in "ABCD"], fontsize=10)
        ax.set_title(YEAR_LABEL[year], fontsize=12, loc="left"); style(ax)
    axes[0].set_ylabel("outer-fold validation balanced accuracy")
    fig.suptitle("Development comparison, nested participant-grouped CV (same folds for A-D; development scores, not test results)",
                 x=0.01, ha="left", fontsize=12.5)
    fig.text(0.01, -0.03, "Dots = 5 outer folds; bar = mean; dotted line = chance. Redundancy screen fitted inside each "
             "training fold (corrected run). Source: reports/runs/improvement/comparison_in_fold_screening/tables/folds.csv",
             fontsize=9.5, color=MUTED)
    fig.tight_layout()
    save(fig, "fig4_model_comparison_nested_cv")


def fig5_train_val():
    F = _nested()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, year in zip(axes, ["INS-W_2", "INS-W_3"]):
        for i, k in enumerate("ABCD"):
            g = F[(F.year == year) & (F.config == k)]
            tr, va = g.train_balanced_accuracy.mean(), g.balanced_accuracy.mean()
            ax.plot([i, i], [va, tr], color=CFG_COLOR[k], lw=2, alpha=0.6)
            ax.scatter([i], [tr], marker="s", s=80, color="white", edgecolors=CFG_COLOR[k], linewidths=2, zorder=3)
            ax.scatter([i], [va], marker="o", s=80, color=CFG_COLOR[k], zorder=3)
            ax.text(i + 0.12, tr, f"{tr:.2f}", va="center", fontsize=10.5, color=INK)
            ax.text(i + 0.12, va, f"{va:.2f}", va="center", fontsize=10.5, color=INK)
        ax.axhline(0.5, color=MUTED, ls=":", lw=1.2)
        ax.set_xticks(range(4), [CFG_LABEL[k] for k in "ABCD"], fontsize=10)
        ax.set_xlim(-0.5, 3.7); ax.set_ylim(0.45, 1.0)
        ax.set_title(YEAR_LABEL[year], fontsize=12, loc="left"); style(ax)
    axes[0].set_ylabel("balanced accuracy (mean of 5 outer folds)")
    h = [plt.Line2D([], [], marker="s", ls="", mfc="white", mec=INK, ms=9, label="training (outer-training participants)"),
         plt.Line2D([], [], marker="o", ls="", color=INK, ms=9, label="validation (held-out outer fold)")]
    axes[0].legend(handles=h, frameon=False, loc="upper left")
    fig.suptitle("Training vs. validation, nested participant-grouped CV: gradient boosting fits training participants "
                 "closely but does not transfer", x=0.01, ha="left", fontsize=12.5)
    fig.text(0.01, -0.03, "Large training-validation gap for C and D (overfitting); development scores. "
             "Source: reports/runs/improvement/comparison_in_fold_screening/tables/folds.csv", fontsize=9.5, color=MUTED)
    fig.tight_layout()
    save(fig, "fig5_train_vs_validation")


if __name__ == "__main__":
    fig1_timeline(); fig2_confusion(); fig3_ba(); fig4_models(); fig5_train_val()
    print("written to", OUT)
