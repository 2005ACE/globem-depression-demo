# Final results reference (verified against saved outputs)

Every number here was read from the file listed next to it (paths relative to the repository
root). Numbers from **different evaluation settings are not directly comparable** and are kept
in separate sections:

| Setting | Data | Role | Section |
|---|---|---|---|
| **S1. Year 2 grouped CV** | 168 Year 2 training participants, 5 folds | model selection (development) | 4 |
| **S2. Year 2 held-out test** | 43 Year 2 participants | **exploratory** (inspected more than once) | 5 |
| **S3. Location CV** | same as S1 | development comparison | 6 |
| **S4. Frozen cross-year evaluation** | trained on Years 2-3, evaluated **once** on Year 4 | the only pre-registered held-out result | 7 |
| **S5. Improvement round, nested grouped CV** | Year 2 training participants; Year 3; separately | development comparison | 8 |

## 1. Target definition and its uncertainties
* **Primary label `y_dep_subscale`:** the depression items of the weekly PHQ-4 (GLOBEM column
  `dep_weekly_subscale`), elevated = 1. The cut-off (sub-score >= 3, the usual PHQ-2 cut-off)
  is **inferred from the data, not documented** (`docs/methods.md`, label section).
* **Secondary label `y_phq4_total`:** GLOBEM's `dep` = PHQ-4 total > 2 (**documented**). It mixes
  two anxiety and two depression items, so it is not a pure depression measure.
* **Recall period of the weekly survey: unknown.** The standard PHQ-4 asks about the last
  2 weeks, but GLOBEM's weekly EMA wording is not documented. We therefore describe the task as
  estimating survey-reported symptoms from *preceding* behavior, not as matching windows.
* **Excluded surveys:** rows without a PHQ-4 total (end-of-term BDI-II rows; a different
  instrument), rows with a missing sub-scale label (never imputed), and (amendment 1) any
  (participant, date) pair with more than one weekly PHQ-4 record (Year 4 only: 2 rows).
* Labels are self-reported screening answers, not diagnoses. Year 1 is not used (its labels
  are model-generated; `docs/methods.md`).

## 2. Features (baseline `v2_primary`, 21 features)
Source: `src/build_dataset.py` (`V2`), `docs/feature_definitions.md`.
* Window: cutoff c = survey date - 1; window [c-13, c] = [survey-14, survey-1]. The survey day
  is excluded because surveys have a date but no time.
* **Provided GLOBEM `14dhist` summaries at the cutoff (raw version; never `_norm`/`_dis`)**, 10:
  `sleep_asleep_min_per_night`, `sleep_inbed_min_per_night`, `sleep_efficiency`,
  `sleep_latency_min`, `sleep_awake_min_per_night`, `steps_daily_mean`, `steps_daily_std`,
  `sedentary_bout_mean_min`, `sedentary_bout_max_min`, `active_bout_mean_min`.
* **Computed by us from daily values over the same 14 days**, 11:
  `sleep_asleep_min_daily_std`, `sleep_asleep_min_trend`, `steps_trend`,
  `screen_min_daily_mean`, `screen_min_daily_std`, `screen_min_trend`, `unlocks_daily_mean`,
  `screen_night_min_daily_mean`, `coverage_sleep`, `coverage_steps`, `coverage_screen`
  (spreads/trends need >= 4 observed days; trends = OLS slope per day).
* `v1_all_features` (23) = v2 + `unlock_session_mean_min`, `unlock_session_std_min`. These two
  provided screen summaries were excluded from v2 because their window-edge timing could not be
  verified (`reports/tables/audit_screen_14dhist_check.csv`). **v2 keeps all daily screen features.**
* Verified facts used: `14dhist` on day d covers [d-13, d]
  (`reports/tables/audit_14dhist_window_check.csv`); `_norm` uses whole-study statistics, i.e.
  future data (`reports/tables/audit_norm_leakage_check.csv`).

## 3. Preprocessing, coverage and modeling rules
* **Coverage rule (per example, fixed before modeling):** keep a survey only if >= 7 of the 14
  days have Fitbit data (sleep or steps) **and** >= 7 have phone screen data.
* **Fitted inside each training fold** (`src/preprocess.py`): infinities -> missing; drop
  features > 50% missing or constant in the training fold; median imputation plus missingness
  indicators; standardization (logistic regression only). Missing values are never set to zero.
* **Threshold:** 0.5 on predicted probability, never tuned.
* **Models and grids** (`src/train.py`, `src/improve_models.py`):

| Model | Fixed settings | Grid |
|---|---|---|
| Dummy | strategy = prior | none |
| Logistic regression | L2 penalty, lbfgs, max_iter 5000, random_state 42 | C {0.01, 0.1, 1, 10} x class_weight {None, balanced} (smaller C = stronger regularization) |
| Random forest | 300 trees, random_state 42 | max_depth {5, 10, None} x min_samples_leaf {2, 5, 10} x class_weight {None, balanced} |
| HistGradientBoosting (S5 only) | learning_rate 0.05, l2_regularization 1.0, class_weight balanced, no early stopping, random_state 42 | max_depth {2, 3} x max_iter {100, 300} x min_samples_leaf {20, 50} |

* Selection metric everywhere: balanced accuracy (`GridSearchCV`, refit on balanced accuracy).

## 4. S1: Year 2 grouped cross-validation (model selection; development scores)
Counts: `reports/tables/exclusions_INS-W_2.csv`, `reports/tables/split_summary_INS-W_2.csv`.
Year 2: 2,256 rows -> 2,051 weekly PHQ-4 -> 2,034 labelled -> 2,030 with any data -> **1,688
examples / 211 participants** after coverage. Training partition: **1,345 examples / 168
participants**, prevalence 17.7%; 5 folds of 32-35 participants. Split: `StratifiedGroupKFold`,
seed 42, persisted in `outputs/split_INS-W_2.json` (local; contains IDs).

Mean +- SD over 5 folds:

| Feature set, label | Model | Selected settings | CV balanced accuracy | Source |
|---|---|---|---|---|
| v2, primary | **logistic regression** | C = 0.01, balanced | **0.547 +- 0.031** | `reports/runs/v2_primary/tables/cv_best_y_dep_subscale.csv` |
| v2, primary | random forest | depth 10, leaf 10, balanced | 0.517 +- 0.004 | same |
| v2, secondary | **logistic regression** | C = 10, balanced | **0.583 +- 0.027** | `reports/runs/v2_primary/tables/cv_best_y_phq4_total.csv` |
| v2, secondary | random forest | depth None, leaf 2, balanced | 0.582 +- 0.034 | same |
| v1, primary | logistic regression | C = 1, balanced | 0.553 +- 0.033 | `reports/runs/v1_all_features/tables/cv_best_y_dep_subscale.csv` |
| v1, primary | random forest | depth 5, leaf 10, balanced | 0.520 +- 0.011 | same |

Other v2 primary LR CV metrics (same file): ROC-AUC 0.541, average precision 0.222 (prevalence
0.178), precision 0.215, recall 0.477. Training-fold scores were not saved for S1. For the same
specification, the S5 diagnostics give training BA 0.617 vs. validation 0.547
(`reports/runs/improvement/diagnostics/tables/train_vs_validation.csv`, C = 0.01).

## 5. S2: Year 2 held-out test (43 participants, 343 examples, 60 positive): EXPLORATORY
v1 was scored first. v2 was then scored on the **same** participants after the screen-summary
issue was found, so neither counts as an untouched test. Source:
`reports/runs/<set>/tables/model_comparison_<label>.csv`. 95% CIs: participant bootstrap (section 9).

| Set, label | Model | Balanced accuracy [95% CI] | ROC-AUC [CI] | AP | Precision | Recall | TN/FP/FN/TP |
|---|---|---|---|---|---|---|---|
| v2, primary | dummy | 0.500 | 0.500 | 0.175 | 0 | 0 | 283/0/60/0 |
| v2, primary | **LR (selected)** | **0.537 [0.428, 0.649]** | 0.587 [0.449, 0.721] | 0.220 | 0.198 [0.092, 0.316] | 0.533 [0.306, 0.756] | 153/130/28/32 |
| v2, primary | RF | 0.526 [0.464, 0.608] | 0.556 | 0.215 | 0.229 | 0.183 | 246/37/49/11 |
| v1, primary | LR (selected) | 0.585 [0.480, 0.685] | 0.600 [0.464, 0.729] | 0.242 | 0.230 | 0.583 | 166/117/25/35 |
| v2, secondary | LR (selected) | 0.449 [0.368, 0.542] | 0.462 | 0.549 | 0.508 | 0.500 | 61/92/95/95 |
| v2, secondary | RF | 0.490 [0.412, 0.571] | 0.491 | 0.543 | 0.546 | 0.595 | 59/94/77/113 |
| v1, secondary | LR | 0.460 [0.374, 0.557] | see source | | | | |
| v1, secondary | **RF (selected by CV: 0.587 +- 0.025; depth 5, leaf 5, balanced)** | 0.493 [0.407, 0.585] | see source | | | | |

Accuracy (same files): dummy 0.825, v2 LR 0.539. Every test balanced-accuracy CI includes 0.5.
Test prevalence: 17.5% primary, 55.4% secondary (`test_counts_*.json`, `split_summary_INS-W_2.csv`).

## 6. S3: Location comparison (CV only, S1 participants and folds; development scores)
Source: `reports/runs/location_cv/tables/cv_compare_summary.csv`,
`cv_compare_paired_differences.csv`; plan `docs/location_cv_plan.md`.

| Variant (features) | LR CV BA | RF CV BA |
|---|---|---|
| A sleep + activity (15) | 0.520 +- 0.022 | 0.500 +- 0.000 |
| B A + location (19) | 0.520 +- 0.021 | 0.501 +- 0.010 |
| C v2 (21) | 0.547 +- 0.031 | 0.517 +- 0.004 |
| D v2 + location (25) | 0.539 +- 0.042 | 0.500 +- 0.013 |

The pre-set rule (best mean BA; ties within 0.01 go to fewer features) selected C = the v2
logistic regression. Location did not improve CV. Test set not used.

## 7. S4: Frozen cross-year evaluation on Year 4 (run once)
Protocol: `docs/cross_year_protocol.md` (frozen at `2f3419b`, amendment 1 at `50d4db8`).
Frozen record: `reports/runs/cross_year/frozen_pipeline.json` (features, settings, SHA-256 of
each model). Results: `reports/runs/cross_year/cross_year_results.csv`.
* Training: all eligible Year 2 (1,688 examples / 211 participants) + Year 3 (877 / 133;
  `reports/runs/cross_year/exclusions_INS-W_3.csv`). Training prevalence 0.1875 (primary),
  0.5053 (secondary). Models: LR C = 0.01 balanced (primary), LR C = 10 balanced (secondary),
  hyperparameters taken from S1 with **no re-tuning**.
* Year 4 exclusions (`reports/runs/cross_year/exclusions_INS-W_4.csv`): 2,174 rows -> 1,975
  weekly PHQ-4 -> 1,970 labelled -> 1,968 after amendment 1 -> 1,966 with any data -> **1,616
  examples / 190 participants**. Prevalence 18.1% (primary), 44.1% (secondary).

| Label | Model | Balanced accuracy [95% CI] | ROC-AUC [CI] | AP [CI] | Precision [CI] | Recall [CI] | F1 [CI] | Accuracy | TN/FP/FN/TP |
|---|---|---|---|---|---|---|---|---|---|
| primary | **frozen LR** | **0.550 [0.508, 0.597]** | 0.573 [0.502, 0.641] | 0.206 [0.159, 0.260] | 0.231 [0.170, 0.298] | 0.382 [0.294, 0.471] | 0.288 [0.224, 0.355] | 0.657 | 950/373/181/112 |
| primary | dummy | 0.500 | 0.500 | 0.181 | 0 | 0 | 0 | 0.819 | 1323/0/293/0 |
| secondary | frozen LR | 0.559 [0.525, 0.594] | 0.591 [0.543, 0.639] | 0.515 [0.453, 0.585] | 0.529 [0.456, 0.601] | 0.401 [0.340, 0.462] | 0.456 [0.399, 0.512] | 0.578 | 648/255/427/286 |
| secondary | dummy | 0.500 | 0.500 | 0.441 | 0.441 | 1.000 | 0.612 | 0.441 | 0/903/0/713 |

Pre-declared reading: "above chance in the cross-year setting" because the BA CI's lower
bound is > 0.5. The margin is small and precision is low. **Returning participants:** the paper's
overlap table implies about 113 of 195 Year 4 participants (~58%) also took part in Year 2
and/or 3. IDs cannot be linked across years, so this is **cross-year performance with possible
returning participants**, not performance on entirely new people. How the overlap affects the
estimate or the intervals has not been established.

## 8. S5: Improvement round, nested participant-grouped CV (development scores)
Plan: `docs/improvement_plan.md`; diagnostics: `docs/improvement_diagnostics.md`; results:
`docs/improvement_results.md`. Data: Year 2 training participants (1,345 / 168, prevalence
17.7%) and Year 3 (877 / 133, 20.9%), **each validated separately**. Outer: 5 fixed folds per
year (Year 3: `StratifiedGroupKFold` seed 42). Inner: 3 grouped folds (seed 42) for tuning.
Configurations: A = LR baseline 21; B = LR + time-based candidates; C = gradient boosting 21;
D = gradient boosting + time-based candidates.

**Corrected run (cite this one):** the redundancy screen is fitted inside every training fold.
Source: `reports/runs/improvement/comparison_in_fold_screening/tables/summary.csv`. Mean +- SD
over 5 outer folds:

| Year | Config | Train BA | Validation BA | AP (prevalence) | ROC-AUC | Precision | Recall |
|---|---|---|---|---|---|---|---|
| Y2 | A | 0.629 | 0.539 +- 0.038 | 0.238 (0.177) | 0.540 | 0.212 | 0.458 |
| Y2 | B | 0.618 | 0.540 +- 0.038 | 0.253 | 0.542 | 0.243 | 0.373 |
| Y2 | C | 0.875 | 0.511 +- 0.012 | 0.200 | 0.525 | 0.191 | 0.279 |
| Y2 | D | 0.899 | 0.503 +- 0.027 | 0.200 | 0.511 | 0.178 | 0.270 |
| Y3 | A | 0.625 | 0.516 +- 0.013 | 0.274 (0.209) | 0.581 | 0.313 | 0.270 |
| Y3 | B | 0.637 | 0.520 +- 0.033 | 0.280 | 0.565 | 0.232 | 0.283 |
| Y3 | C | 0.893 | 0.497 +- 0.043 | 0.225 | 0.496 | 0.202 | 0.253 |
| Y3 | D | 0.929 | 0.526 +- 0.037 | 0.240 | 0.532 | 0.233 | 0.313 |

Paired BA differences from A (`.../paired_differences_vs_A.csv`): B +0.001 (Y2, 3/5 folds) and
+0.004 (Y3, 2/5); C -0.028 / -0.019; D -0.036 / +0.009. Selection rule (gain >= 0.02 in both
years, >= 4/5 folds, AP not lower): **nothing passed; A kept** (`.../selection.json`).
Hyperparameters chosen per fold: `.../folds.csv`; all inner grid scores:
`.../inner_grid_all_hyperparameters.csv`. Reference: A with the frozen settings, untuned,
gives 0.547 (Y2) and 0.524 (Y3) (`.../reference_frozen_hyperparameters_untuned.csv`).
The original run (screen fitted before splitting) is kept in
`reports/runs/improvement/comparison/` and is superseded. Its Year 2 numbers are identical,
and Year 3 D differs slightly (BA 0.518).

These S5 numbers are not comparable to S2 or S4: different training sets, nested tuning, and
fold-level averaging.

## 9. How the confidence intervals were computed
`participant_bootstrap` in `src/evaluate.py`: 1,000 resamples (seed 42) of **participants**
with replacement, keeping all of each sampled participant's weeks. Predictions are fixed (the
model is not refit). Each metric is recomputed per resample at threshold 0.5. A resample with
only one class is skipped. The CI is the 2.5th and 97.5th percentiles. It describes uncertainty
over participants as sampled in the evaluation cohort. It does not account for model-selection
uncertainty or for returning participants. The CV "+-" values are SDs over 5 folds, not CIs.

## 10. Environment and seeds
Python 3.13.1, macOS (Apple silicon, 8 GB RAM); pandas 2.2.3, NumPy 2.1.3, scikit-learn 1.5.2,
SciPy 1.18.1 (`requirements.txt`, `requirements-lock.txt`). Seeds: `random_seed: 42` in
`config.yaml` is used for the Year 2 split and folds, the Year 3 folds, the inner folds, the
bootstrap and the learning-curve subsets. LR, RF and gradient boosting use `random_state` 42.
Reproduction status: `docs/reproducibility.md`.

## 11. Limitations
* Labels: self-report; inferred sub-scale cut-off; undocumented recall period; secondary label
  mixes anxiety and depression.
* Year 2 test: small (43 participants) and exploratory (inspected more than once).
* Year 4: possible returning participants (~58%, from the paper's overlap counts); one university;
  2021 cohort (pandemic period).
* Coverage rule removed 17% (Y2), 28% (Y3) and 18% (Y4) of examples with data
  (`exclusions_*.csv`). The models may therefore favor consistent device users.
* Provided Fitbit summaries are missing for almost all first-week surveys in Year 2
  (`reports/runs/improvement/diagnostics/tables/provided_summary_missingness_by_survey_week.csv`).
  Imputation and indicators use the missing pattern but do not recover the information.
* Surveys are about weekly but windows are 14 days, so consecutive examples share days, and
  each person contributes several surveys. Splits and bootstrap are participant-level for this reason.
* Effects are small. Several feature-label associations differ in sign between Year 2 and
  Year 3 (`.../diagnostics/tables/univariate_auc.csv`).
