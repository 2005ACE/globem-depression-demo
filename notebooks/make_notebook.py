"""Generates results_overview.ipynb (kept as code so the notebook is easy to review/diff)."""
import nbformat as nbf
from pathlib import Path

C, M = nbf.v4.new_code_cell, nbf.v4.new_markdown_cell
cells = [
    M("# GLOBEM Year 2 - aggregate exploration and results\n\n"
      "Aggregate outputs only. This notebook never displays participant IDs or individual rows. "
      "Reads the aggregate tables in reports/ (run the pipeline or ./reproduce.sh first if they are missing)."),
    C("import json, sys\nfrom pathlib import Path\nimport pandas as pd, numpy as np\n"
      "import matplotlib.pyplot as plt\nfrom IPython.display import Image, display, Markdown\n"
      "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
      "sys.path.insert(0, str(ROOT / 'src'))\nT = ROOT/'reports/tables'\n"
      "pd.set_option('display.width', 200)"),
    M("## 1. Labels\n`dep` = PHQ-4 total > 2 (depression **and** anxiety items). "
      "Our primary target is the PHQ-4 depression subscale (2 items). Its cut-off (>= 3) is "
      "**inferred from the data** (below), not documented."),
    C("pd.read_csv(T/'audit_labels_by_year.csv')[['year','participants','rows_with_phq4_total',"
      "'rows_with_BDI2_only (end-term)','subscale_prevalence','dep_prevalence_weekly_rows']]"),
    C("s = pd.read_csv(T/'audit_subscale_vs_phq4_total.csv')\n"
      "piv = s.pivot(index='phq4_total', columns='year', values='share_depression_subscale_positive')\n"
      "ax = piv.plot(marker='o', figsize=(6,3.2), color=['#2a78d6','#eb6834','#1baf7a'])\n"
      "ax.set_ylabel('share subscale-positive'); ax.set_title('Depression subscale vs PHQ-4 total', loc='left')\n"
      "ax.spines[['top','right']].set_visible(False); plt.show()"),
    M("## 2. Timing checks (inferred from data)\n`14dhist` on date d = days [d-13, d] for steps and sleep. "
      "Screen 14dhist summaries do not match daily aggregates (timing unverified -> excluded from v2). "
      "`_norm` uses whole-study statistics."),
    C("w = pd.read_csv(T/'audit_14dhist_window_check.csv')\n"
      "w.pivot_table(index=['modality','hist_feature'], columns='candidate_window', values='match_rate')"),
    C("pd.read_csv(T/'audit_screen_14dhist_check.csv')"),
    C("pd.read_csv(T/'audit_norm_leakage_check.csv')"),
    M("## 3. Examples, exclusions, and split"),
    C("pd.read_csv(T/'exclusions_INS-W_2.csv')"),
    C("pd.read_csv(T/'split_summary_INS-W_2.csv')"),
    C("from build_dataset import FEATURE_COLUMNS\n"
      "ex = pd.read_parquet(ROOT/'outputs/examples_INS-W_2.parquet')  # local only\n"
      "fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))\n"
      "for m, c in zip(['sleep','steps','screen'], ['#2a78d6','#eb6834','#1baf7a']):\n"
      "    axes[0].hist(ex[f'coverage_{m}']*14, bins=np.arange(6.5, 15.5), histtype='step', lw=2, color=c, label=m)\n"
      "axes[0].set_xlabel('observed days in 14-day window'); axes[0].legend(frameon=False)\n"
      "axes[0].set_title('Coverage of kept examples', loc='left')\n"
      "miss = ex[FEATURE_COLUMNS].isna().mean().sort_values()\n"
      "axes[1].barh(miss.index, miss.values, color='#9ec5f0'); axes[1].tick_params(axis='y', labelsize=7)\n"
      "axes[1].set_title('Missing share per feature', loc='left')\n"
      "for a in axes: a.spines[['top','right']].set_visible(False)\nplt.tight_layout(); plt.show()"),
    C("wk = ex.assign(week=((ex.survey_date - ex.survey_date.min()).dt.days // 7))\n"
      "g = wk.groupby('week').agg(examples=('y_dep_subscale','size'), prevalence=('y_dep_subscale','mean'))\n"
      "g[g.examples >= 20].round(3).T  # weeks with >= 20 surveys only"),
    M("## 4. Model comparison\nCV = participant-grouped 5-fold on training participants (model selection). "
      "Test = 43 held-out participants, frozen models, participant-bootstrap CIs.\n\n"
      "**All test results are exploratory**: v1 (all 23 features) was scored on the test set first; v2 "
      "(primary feature set, 21 features) was re-scored on the same participants after two screen features "
      "were removed."),
    C("RUNS = ROOT/'reports/runs'\n"
      "for fs in ['v2_primary', 'v1_all_features']:\n"
      "    for t in ['y_dep_subscale', 'y_phq4_total']:\n"
      "        display(Markdown(f'### {fs} - {t}'))\n"
      "        display(pd.read_csv(RUNS/fs/'tables'/f'model_comparison_{t}.csv').set_index('model').T)"),
    C("F2 = RUNS/'v2_primary'/'figures'\n"
      "for f in ['cv_vs_test_y_dep_subscale','roc_pr_y_dep_subscale','confusion_matrices_y_dep_subscale',"
      "'cv_vs_test_y_phq4_total']:\n    display(Image(F2/f'{f}.png', width=800))"),
    M("## 5. Patterns (v2, not causal)\nLR coefficients are per 1 SD after scaling. `sleep_efficiency` and "
      "`sleep_awake_min_per_night` correlate at about -0.97, so their separate coefficients are unstable; "
      "the univariate table shows both point the same way (worse sleep continuity in elevated weeks)."),
    C("T2 = RUNS/'v2_primary'/'tables'\n"
      "display(pd.read_csv(T2/'lr_coefficients_y_dep_subscale.csv').head(10))\n"
      "display(pd.read_csv(T2/'univariate_differences_train_y_dep_subscale.csv').head(10))\n"
      "display(Image(F2/'feature_patterns_y_dep_subscale.png', width=900))"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, Path(__file__).with_name("results_overview.ipynb"))
