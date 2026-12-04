# Improvement round: plan (written and committed before the comparison was run)

> **Note added after the run (the plan below is otherwise unedited):** the redundancy screen
> in section 3 was computed on all development rows of both years before splitting into folds.
> It used no labels, but it did see outer validation folds. A corrected comparison with the
> screen fitted inside every training fold is reported in `docs/improvement_results.md`
> ("Correction"); the selection rule and everything else are unchanged.

**Scope:** one focused attempt to improve the depression-subscale classifier through feature
engineering and justified model choice. The completed work is not changed: baseline
`bb76268`, the frozen Years 2-3 pipeline and the one-time Year 4 result (balanced accuracy 0.550,
precision 0.231, recall 0.382) stay as they are. **Year 4 is not loaded** (`dev_common.py`
asserts this) and **the 43 Year 2 held-out participants are not loaded**.

## 1. Development data and folds (fixed)
| Year | Participants | Examples | Prevalence | Folds |
|---|---:|---:|---:|---|
| INS-W_2 | 168 (original training participants only) | 1,345 | 17.7% | the existing 5 participant-grouped CV folds (`outputs/split_INS-W_2.json`) |
| INS-W_3 | 133 (all eligible) | 877 | 20.9% | 5 new participant-grouped folds: StratifiedGroupKFold, shuffle, seed 42 (`outputs/dev_folds_INS-W_3.json`, created once) |

The two years are validated **separately**. Returning participants cannot be linked across
years, so pooling them could put the same person in both training and validation folds.
Weekly rows are never split at random; every participant's weeks stay in one fold.
Fold sizes: `reports/runs/improvement/diagnostics/tables/dev_folds.csv`.

## 2. Target, window, coverage (unchanged)
* Target: `y_dep_subscale` (PHQ-4 depression items, cut-off >= 3, inferred).
* Window: cutoff c = survey date - 1; window [c-13, c] = [survey-14, survey-1].
* Example coverage rule: >= 7 of 14 days of Fitbit (sleep or steps) **and** >= 7 of phone screen.
* Threshold: 0.5 for every configuration.

## 3. Candidate temporal features
What already exists in the baseline (21 features): night-to-night spread of sleep duration;
day-to-day spread of steps and screen minutes; OLS 14-day trends of sleep, steps and screen
minutes; per-source coverage fractions. So variability, trends and coverage are already partly
covered.

Ten candidates were computed from **verified daily values only** (the same daily signals the
baseline uses; no re-aggregation of provided rolling summaries, no zero-filling, no
`_norm`/`_dis`). Halves: prior week [c-13, c-7], recent week [c-6, c].
Minimum data: >= 3 observed days in **each** half for recent-minus-prior; >= 3 consecutive-day
pairs for day-to-day change; >= 4 observed days for a spread; gap and coverage-change features
are always defined. Otherwise the value is missing and is imputed inside training folds.

**Screening rule (unsupervised; no labels used).** Drop a candidate if its |Spearman rho| with
any baseline feature (or an already-kept candidate) is >= 0.85 in either year, because it would
mostly repeat information already present. Result
(`diagnostics/tables/candidate_screening.csv`):

| Candidate | Most similar existing feature (rho Y2 / Y3) | Kept |
|---|---|---|
| sleep minutes, recent minus prior week | sleep trend (0.79 / 0.77) | yes |
| steps, recent minus prior week | steps trend (0.78 / 0.82) | yes |
| screen minutes, recent minus prior week | screen trend (0.87 / 0.89) | no |
| sleep mean absolute night-to-night change | sleep spread (0.88 / 0.93) | no |
| steps mean absolute day-to-day change | steps spread (0.88 / 0.94) | no |
| longest run of days without Fitbit data | Fitbit coverage (-0.97 / -0.97) | no |
| longest run of days without phone data | screen coverage (-1.00 / -0.97) | no |
| spread of daily unlock counts | mean unlocks (0.68 / 0.74) | yes |
| Fitbit coverage, recent minus prior week | steps coverage (-0.50 / -0.33) | yes |
| phone coverage, recent minus prior week | screen coverage / trend (-0.59 / 0.28) | yes |

Improved temporal set = baseline 21 + 5 kept = **26 features**. Rationale: a *change* between
the two weeks (a recent drop in sleep or activity, or a recent drop in wearing or using the
devices) and variability of phone checking are not captured by 14-day averages.

## 4. Configurations (exactly four)
| | Model | Features | Hyperparameter grid (tuned in inner folds) |
|---|---|---|---|
| A | logistic regression (existing baseline pipeline) | baseline 21 | C {0.01, 0.1, 1, 10} x class_weight {none, balanced} (unchanged) |
| B | logistic regression | temporal 26 | same as A |
| C | HistGradientBoostingClassifier | baseline 21 | max_depth {2, 3} x max_iter {100, 300} x min_samples_leaf {20, 50}; fixed learning_rate 0.05, l2_regularization 1.0, class_weight balanced, no early stopping, seed 42 |
| D | same as C | temporal 26 | same as C |

**Why this boosting model:** scikit-learn's histogram gradient boosting is already installed,
handles missing values natively (no imputation needed), is fast on ~1,000 rows on a laptop, and
can model non-linear effects and interactions that logistic regression cannot. The grid is small
(8 combinations), with shallow trees, large leaves and L2 regularization, because the
diagnostics show a flexible model memorizes these participants easily.

Preprocessing inside every training fold: infinities to missing, drop features > 50% missing or
constant. A and B then use median imputation with missingness indicators and standardization.
C and D pass the remaining missing values to the boosting model.

## 5. Evaluation: nested participant-grouped CV
* **Outer loop:** the fixed 5 folds of each year. Each outer validation fold is used only to
  score the configuration after tuning. These are **development scores**, not test results.
* **Inner loop:** 3 participant-grouped folds (StratifiedGroupKFold, seed 42) inside the outer
  training participants. The hyperparameters are chosen there by balanced accuracy, and the
  model is then refit on all outer-training participants.
* Reported per configuration and year: outer-fold training and validation balanced accuracy,
  average precision with prevalence, ROC-AUC, precision, recall, predicted-positive rate, the
  hyperparameters chosen in each fold, and all inner grid scores. Fold-level paired differences
  from A use identical folds.
* Reference only (not a candidate): A's frozen hyperparameters (C = 0.01, balanced) without
  tuning, to connect with the earlier 0.547.

## 6. Selection rule (fixed now)
A configuration replaces A only if, **in both Year 2 and Year 3**:
1. the mean outer-fold balanced-accuracy gain over A is >= +0.02, **and**
2. balanced accuracy is higher than A in >= 4 of 5 folds, **and**
3. the mean average precision is not lower than A's.

If several pass, take the simplest, in the order A < B < C < D (linear before boosting, fewer
features first). If none passes, **keep A**. The result is a development recommendation only:
nothing is refrozen and Year 4 is not re-evaluated in this round. The comparison script runs
once and refuses to overwrite its results.

## 7. Commands
```bash
cd src
../.venv/bin/python -W ignore temporal_features.py   # build candidate features (local)
../.venv/bin/python -W ignore diagnose.py            # Step 1 diagnostics (already run)
../.venv/bin/python -W ignore improve_compare.py     # Step 3 comparison (run once)
```
