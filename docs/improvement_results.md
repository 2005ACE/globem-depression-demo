# Improvement round: comparison results (development scores)

Plan, committed before this run: `docs/improvement_plan.md` (commit `9808238`). Diagnostics:
`docs/improvement_diagnostics.md`. Code: `src/improve_compare.py` (run once). Tables and
figures: `reports/runs/improvement/comparison/`.

> The two tables below are from the **original** run (screen fitted before splitting). The
> **corrected** run, which is the one to cite, is in the last section ("Correction"); it changes
> only Year 3 B/D slightly and not the conclusion.

All numbers are **development scores** from nested participant-grouped cross-validation on
development participants (Year 2 training participants; Year 3). They are **not** independent
test results. No Year 4 data and no Year 2 held-out participants were used.

## Every configuration and hyperparameter tried (complete list)
| Config | Model | Features | Grid searched in the inner folds |
|---|---|---:|---|
| A | logistic regression (baseline) | 21 | C {0.01, 0.1, 1, 10} x class_weight {none, balanced} |
| B | logistic regression | 26 (21 + 5 temporal) | same |
| C | HistGradientBoosting | 21 | max_depth {2, 3} x max_iter {100, 300} x min_samples_leaf {20, 50}; learning_rate 0.05, L2 1.0, balanced |
| D | HistGradientBoosting | 26 | same |

4 configurations x 8 grid points x 5 outer folds x 3 inner folds x 2 years. Every inner score is
in `inner_grid_all_hyperparameters.csv`, and the hyperparameters chosen in each outer fold are in
`folds.csv`. Before the plan, the diagnostics also fitted LR at six C values and one fixed
boosting probe (`docs/improvement_diagnostics.md`). Nothing else was run.

## Results (mean +- SD over 5 outer folds; threshold 0.5)
| Year | Config | Train BA | **Validation BA** | Avg. precision (prevalence) | ROC-AUC | Precision | Recall | Flagged |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Y2 | A LR baseline | 0.629 | **0.539 +- 0.038** | 0.238 (0.177) | 0.540 | 0.212 | 0.458 | 40% |
| Y2 | B LR + temporal | 0.618 | **0.540 +- 0.038** | 0.253 | 0.542 | 0.243 | 0.373 | 31% |
| Y2 | C GB baseline | 0.875 | **0.511 +- 0.012** | 0.200 | 0.525 | 0.191 | 0.279 | 26% |
| Y2 | D GB + temporal | 0.899 | **0.503 +- 0.027** | 0.200 | 0.511 | 0.178 | 0.270 | 26% |
| Y3 | A LR baseline | 0.625 | **0.516 +- 0.013** | 0.274 (0.209) | 0.581 | 0.313 | 0.270 | 25% |
| Y3 | B LR + temporal | 0.638 | **0.520 +- 0.033** | 0.280 | 0.565 | 0.232 | 0.283 | 25% |
| Y3 | C GB baseline | 0.893 | **0.497 +- 0.043** | 0.225 | 0.496 | 0.202 | 0.253 | 26% |
| Y3 | D GB + temporal | 0.927 | **0.518 +- 0.039** | 0.243 | 0.531 | 0.224 | 0.292 | 26% |

Reference (not a candidate): A with the frozen hyperparameters (C = 0.01, balanced), untuned,
gives 0.547 +- 0.035 (Y2; same as the original baseline CV) and 0.524 +- 0.051 (Y3). Tuned A
scores slightly lower than untuned A because the inner folds chose different hyperparameters
in different outer folds (see below).

## Paired fold differences from A (identical folds)
| Year | Comparison | BA mean diff (min, max) | Folds BA improved | AP mean diff | Folds AP improved |
|---|---|---|---:|---:|---:|
| Y2 | B - A | +0.001 (-0.022, +0.019) | 3/5 | +0.015 | 4/5 |
| Y2 | C - A | -0.028 (-0.081, +0.028) | 2/5 | -0.038 | 2/5 |
| Y2 | D - A | -0.036 (-0.103, +0.044) | 1/5 | -0.039 | 2/5 |
| Y3 | B - A | +0.004 (-0.022, +0.062) | 2/5 | +0.006 | 2/5 |
| Y3 | C - A | -0.019 (-0.065, +0.047) | 1/5 | -0.049 | 2/5 |
| Y3 | D - A | +0.001 (-0.042, +0.069) | 2/5 | -0.031 | 1/5 |

## Selection (rule fixed in the plan)
Required in **both** years: mean BA gain >= +0.02, BA better in >= 4/5 folds, and AP not lower.
**No configuration passed** (`selection.json`), so **A, the existing baseline, is kept.**

## What we learn
* **Temporal features (B vs A):** essentially no change in balanced accuracy (+0.001, +0.004).
  There is a small, inconsistent rise in average precision (+0.015 in Year 2, 4/5 folds;
  +0.006 in Year 3, 2/5 folds), well inside fold-to-fold noise.
* **Gradient boosting (C, D vs A):** worse or equal. Boosting reached training BA of 0.87-0.93
  but validation BA of 0.50-0.52: it fits the training participants closely without that
  transferring to new ones, as in the diagnostics. Its average precision was lower than A's in both years.
* **Hyperparameter choice is itself unstable.** Within a single configuration, the inner folds
  picked C anywhere from 0.01 to 10 and sometimes no class weighting. Without class weighting
  the model hardly flags anyone (recall 0.03-0.07 in those folds). With only ~100 training
  participants, the inner CV cannot reliably tell the grid points apart.
* The completed Year 4 result belongs to the original frozen model. Nothing in this round
  changes it or would justify re-running Year 4.

## Correction: redundancy screen fitted inside folds (exploratory re-run)
**What was wrong.** The unsupervised screen that chose 5 of the 10 temporal candidates
(|Spearman rho| >= 0.85 -> drop) was computed on **all development rows of both years before
the data were split into folds** (`src/diagnose.py`). It used no labels, but each outer
validation fold, and the other year, influenced which features B and D received.

**Fix.** `CorrelationScreen` (`src/preprocess.py`) now sits inside the pipeline, after
"infinities -> missing" and before the sparse/constant filter. B and D receive the 21 baseline
features plus all 10 candidates, and the screen is refitted on the training rows of every inner
tuning fold and every outer fold (rule: within one training part, a candidate is dropped if
|rho| >= 0.85 with any baseline feature or earlier-kept candidate). A and C are unchanged.
Command: `cd src && ../.venv/bin/python -W ignore improve_compare.py --screening in_fold`.
Output: `reports/runs/improvement/comparison_in_fold_screening/` (the original results in
`reports/runs/improvement/comparison/` are kept unchanged). Same folds, grids, threshold and
selection rule. Unit test: `test_correlation_screen_is_fitted_on_training_rows_only`.

**Result.** In every outer fold of both years the fold-fitted screen kept the same 5
candidates as the original (`folds.csv`, column `kept_candidates`). Year 2 numbers are
identical. Year 3 changes slightly because the inner tuning folds now fit their own screens:

| Year 3 | Original (pre-split screen) | Corrected (in-fold screen) |
|---|---:|---:|
| B: validation BA / AP | 0.520 / 0.280 | 0.520 / 0.280 |
| D: validation BA / AP | 0.518 / 0.243 | 0.526 / 0.240 |
| D - A, BA mean diff (folds improved) | +0.001 (2/5) | +0.009 (2/5) |
| D - A, AP mean diff | -0.031 | -0.035 |

**No configuration passes the selection rule in the corrected run either**
(`comparison_in_fold_screening/tables/selection.json`), so the conclusion is unchanged:
**A, the baseline, is kept.** The corrected run is the one to cite. Both runs are development
scores on participants used to design the baseline; neither is an independent test.
