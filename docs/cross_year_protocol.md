# Cross-year evaluation protocol (written before any Year 4 evaluation)

Status: **frozen (commit `2f3419b`, amendment 1 in `50d4db8`); evaluated once.** Results:
`reports/runs/cross_year/cross_year_results.csv` (summary in `reports/results_summary.md`). Code: `src/cross_year_eval.py`. Frozen pipeline record:
`reports/runs/cross_year/frozen_pipeline.json` (feature list, hyperparameters, training
counts, SHA-256 of each fitted model, code commit).

## 1. What this evaluation is, and what it is not
It measures **cross-year performance**: a pipeline built on the 2019 and 2020 cohorts (Years
2-3), applied to the 2021 cohort (Year 4). It is **not** a test of generalization to
entirely new people. GLOBEM re-invited earlier participants, and the released IDs cannot be
linked across years, so returning participants cannot be identified or removed.

**Expected overlap [Documented counts, our arithmetic]:** the paper's Table 3 lists Year 4
overlaps as "19 in Year1&2&3, 4 in Year1&2, 4 in Year1&3, 47 in Year2&3, 2/19/20 in
Year1/2/3". Adding the groups that include Year 2 or Year 3 gives **about 113 of 195 Year 4
participants (about 58%)** who also took part in a training year. Those people may be easier
to predict (their own earlier data trained the model), or not; the direction is not
established. *(Wording clarified after the evaluation; the analysis is unchanged.)* What the
overlap does establish is that the result mixes possibly-seen and unseen people, so it is not
a measure of performance on new people. The two kinds of shift are also mixed together: a different year
(including pandemic-era changes in 2020-2021) and partly different people.

## 2. Frozen pipeline (no changes allowed after this commit)
| Item | Frozen value |
|---|---|
| Label (primary) | `dep_weekly_subscale` (PHQ-4 depression sub-scale; cut-off >= 3 inferred, see methods.md) |
| Label (secondary) | `dep` (PHQ-4 total > 2) |
| Examples | weekly PHQ-4 rows only; end-term BDI-II rows dropped; missing labels dropped (never imputed) |
| Window | 14 days before the survey ([survey-14, survey-1]); `14dhist` taken at survey-1 plus daily statistics over the same days |
| Coverage rule | >= 7 of 14 days of Fitbit (sleep or steps) **and** >= 7 days of phone screen data |
| Features | `v2_primary`, 21 raw features: sleep, steps and **daily phone-screen** features. Excludes only the two unverified screen `14dhist` session-length summaries (plus all `_norm`/`_dis` versions and location) |
| Preprocessing | infinities -> missing; drop features > 50% missing or constant in the training data; median imputation + missingness indicators; standardization |
| Model (primary) | logistic regression, L2, lbfgs, C = 0.01, class_weight = balanced |
| Model (secondary label) | logistic regression, C = 10, class_weight = balanced |
| Hyperparameter source | participant-grouped CV on Year 2 training participants (baseline v2; reconfirmed in the location comparison). **No re-tuning on Years 2-3.** |
| Threshold | 0.5 (no tuning) |
| Baseline | dummy classifier predicting the training prevalence |

**Training data:** all eligible Year 2 examples (211 participants, 1,688 examples; this
includes the 43 earlier test participants, whose test role is already used up) plus all
eligible Year 3 examples (133 participants, 877 examples). These were built with the
unchanged code. The fitted models are saved locally in `outputs/frozen/`; their hashes are
in `frozen_pipeline.json`, and the evaluation script refuses to run if a hash changes.

Note: Year 3 lost more examples to the coverage rule (28% of examples with any data) than
Year 2 did (17%). The rule is not changed.

## 3. Evaluation data
Year 4 (INS-W_4), processed by the same `build()` code, with the same label filtering,
window and coverage rule. Exclusion counts for Year 4 will be reported. Before this
protocol was frozen, only the following Year 4 information had been seen: aggregate label
statistics in the Step 1 audit (row and participant counts, 18.0% sub-scale prevalence,
the PHQ-4/sub-scale relationship, survey weekdays) and file sizes. Also seen: feature-file
column headers (schema check). No Year 4 feature values were joined to labels and no model
was applied to Year 4.

## 4. Metrics and uncertainty (fixed now)
Primary: **balanced accuracy** at threshold 0.5 for the primary label. Also reported:
ROC-AUC, average precision with the Year 4 positive rate, precision, recall and F1 for the
elevated class, accuracy, the confusion matrix, example and participant counts. The same
metrics are reported for the dummy baseline and for the secondary label (clearly marked
secondary).

95% CIs: 1,000 participant-level bootstrap resamples of Year 4 participants (seed 42).
*Wording corrected before the evaluation ran:* the bootstrap treats Year 4 participants
as independent draws and describes uncertainty about this cohort. It does not model the
fact that some of them may have contributed training data in an earlier year. We have not
established how that overlap changes the intervals, and it need not make them narrower.
The overlap mainly limits what the result says about **unseen** people, because the
evaluation mixes possibly-seen and unseen participants and they cannot be told apart.

## 5. How results will be described (decided now)
* "Above chance in the cross-year setting" only if the lower bound of the 95% CI for balanced
  accuracy is above 0.50. Otherwise: "not distinguishable from chance".
* Always state: cross-year performance with an estimated ~58% possible returning
  participants; not evidence of generalization to entirely new people.
* No comparison is claimed against the Year 2 within-year test results (those are exploratory).

## 6. Rules
1. The evaluation runs **once** (`evaluate --confirm-protocol`). The script refuses a second
   run if results exist.
2. No feature, hyperparameter, threshold, coverage or label change after seeing Year 4
   results. Any later analysis of Year 4 is labelled **post-hoc / exploratory**.
3. If a genuine bug is found afterwards, it is fixed and the rerun is reported alongside
   the original, both labelled, with the reason.
4. Year 4 participant-level files stay in `outputs/` (git-ignored); only aggregate results
   are committed.

## 7. Amendments (made before any Year 4 result was computed)
**Amendment 1: duplicate survey records.** The first `evaluate` run stopped inside the
example builder, before any prediction or metric was computed. A check found one
(participant, date) pair in Year 4 with two weekly PHQ-4 records. They had different PHQ-4
totals but the same binary labels. The protocol did not say how to handle this. Rule
added: if a (participant, date) pair has more than one weekly PHQ-4 record, all its rows are
dropped as ambiguous (here: 2 rows, 1 participant). Years 2-3 have no such pairs, and their
rebuilt examples were checked to be identical, so the frozen fitted models and their
hashes are unchanged. Nothing else was changed.

## 8. Commands
```bash
cd src
../.venv/bin/python -W ignore cross_year_eval.py freeze                       # done; see frozen_pipeline.json
../.venv/bin/python -W ignore cross_year_eval.py evaluate --confirm-protocol  # run once (after amendment 1)
```
