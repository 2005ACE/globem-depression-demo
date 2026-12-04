# Location features: cross-validation results

Plan (written and committed before running): `docs/location_cv_plan.md` (commit `38f2c97`).
Data: Year 2 **training participants only** (168 participants, 1,345 examples, 17.7%
positive), the existing 5 participant-grouped folds, depression sub-scale label. The Year 2
test set was **not** used: the script drops test rows first and asserts none remain, and
`evaluate.py` refuses these variants.

## All variants attempted (complete list)
Four feature sets x two model families = 8 grid searches. Nothing else was run.

| Variant | Features | Model | Best hyperparameters | Balanced accuracy | Average precision | Precision | Recall |
|---|---:|---|---|---|---|---|---|
| A sleep + activity | 15 | Logistic regression | C = 1, balanced | 0.520 +- 0.022 | 0.231 | 0.198 | 0.412 |
| A sleep + activity | 15 | Random forest | depth 5, leaf 2, no class weight | 0.500 +- 0.000 | 0.202 | 0.000* | 0.000* |
| B A + location | 19 | Logistic regression | C = 10, balanced | 0.520 +- 0.021 | 0.217 | 0.195 | 0.400 |
| B A + location | 19 | Random forest | depth None, leaf 10, balanced | 0.501 +- 0.010 | 0.169 | 0.163 | 0.076 |
| C v2 (A + daily screen) | 21 | Logistic regression | C = 0.01, balanced | **0.547 +- 0.031** | 0.222 | 0.215 | 0.477 |
| C v2 (A + daily screen) | 21 | Random forest | depth 10, leaf 10, balanced | 0.517 +- 0.004 | 0.198 | 0.230 | 0.129 |
| D C + location | 25 | Logistic regression | C = 0.1, balanced | 0.539 +- 0.042 | 0.223 | 0.213 | 0.440 |
| D C + location | 25 | Random forest | depth 5, leaf 2, balanced | 0.500 +- 0.013 | 0.188 | 0.160 | 0.102 |

Balanced accuracy: mean +- SD over 5 folds; other columns: fold means (SDs in the CSV). Precision and recall are at threshold 0.5; chance average
precision is about 0.18 (the positive rate). Full numbers: `reports/runs/location_cv/tables/`.
\*The best A random forest predicts no positive weeks at all, so its precision and recall
are 0 and its balanced accuracy is exactly 0.5.

Consistency check: variant C reproduces the baseline v2 cross-validation exactly (0.547 +-
0.031, same hyperparameters), confirming identical folds and preprocessing.

## Did location help? (paired differences on identical folds)

| Comparison | Model | Balanced accuracy, mean diff (folds improved) | Average precision, mean diff (folds improved) |
|---|---|---|---|
| **B - A** (primary) | Logistic regression | -0.000 (2/5) | -0.014 (0/5) |
| **B - A** (primary) | Random forest | +0.001 (4/5) | -0.033 (1/5) |
| D - C | Logistic regression | -0.008 (2/5) | +0.001 (3/5) |
| D - C | Random forest | -0.016 (1/5) | -0.010 (2/5) |

**Answer: no.** Adding the four location inputs did not improve balanced accuracy, and
average precision was lower in every fold for logistic regression (B - A). The random
forest's gains in precision and recall for B - A (+0.16, +0.08) are an artifact: the A
forest predicted no positives. The fold-to-fold spread (e.g. 0.50-0.59 for C, logistic
regression) is much larger than any difference between variants. With 5 folds this is
descriptive only.

## Selection (rule fixed in the plan)
Highest mean CV balanced accuracy: C + logistic regression (0.547). D + logistic regression
(0.539) is within the 0.01 tie margin; the tie-break prefers fewer features, so **C is
selected**: the `v2_primary` features (sleep, steps and daily phone-screen features; only the two unverified screen summaries excluded) with logistic regression (C = 0.01, balanced). This
is the same pipeline as the baseline. Because it was picked as the best of 8 combinations,
its CV score is optimistic.

## Location timing
See `docs/location_cv_plan.md`: Barnett, cluster/home-based Doryab, radius of gyration,
`locmap`, and `_norm` features were excluded on timing grounds before the comparison.
Location data covered >= 7 of 14 days in 99.5% of the kept examples.
