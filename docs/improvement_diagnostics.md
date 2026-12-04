# Improvement round, Step 1: diagnostics (training/development data only)

Data: Year 2 **original training participants** (168, 1,345 weekly examples) and Year 3
(133, 877), each with its own 5 participant-grouped folds. No Year 4 data and no Year 2 held-out
participants were loaded. Every score here is a **development score**: these participants were
used to design the baseline, so none of it counts as an independent test.
Code: `src/diagnose.py`. Tables and figures: `reports/runs/improvement/diagnostics/`.

## 1. Alignment and timing checks (all passed)
| Check | Year 2 | Year 3 |
|---|---|---|
| cutoff = survey date - 1 for every example | yes | yes |
| (participant, survey date) unique | yes | yes |
| provided steps `14dhist` at the cutoff == mean of daily steps over [survey-14, survey-1] | 100% of rows | 100% |
| examples rebuilt from raw files == saved examples (features and label) | identical | identical |
| new temporal features: window ends at the cutoff (code assertion + unit tests) | yes | yes |

## 2. Class balance and label structure
| | Year 2 (train) | Year 3 |
|---|---:|---:|
| Prevalence (elevated weeks) | 17.7% | 20.9% |
| Median surveys per participant | 9 | 7 |
| Participants never elevated / sometimes / always | 98 / 60 / 10 | 79 / 44 / 10 |
| Share of label variance **between** participants | 56% | 63% |

Most of the variation in the label is *who* the student is rather than *which week* it is. Over
half the students are never elevated. A model scored on new students must therefore tell
people apart from 14 days of sensor data, and people differ in phone and Fitbit habits for
many reasons unrelated to mood.

## 3. Missingness
Phone screen features are almost always present. The **provided Fitbit `14dhist` summaries**
(10 sleep/steps features) are missing for 23-24% of Year 2 and 6-11% of Year 3 examples. The
missingness is concentrated in each participant's **first survey week**: 99% missing in Year 2
and 41% in Year 3, versus about 1% afterwards (`provided_summary_missingness_by_survey_week.csv`).
Our own daily-based statistics over the same days are rarely missing (0-3%). Inference (not
documented by GLOBEM): the provided rolling summaries seem to start only after a run-in period.
In the logistic-regression models these values are median-imputed (medians learned in the
training folds) and a missingness indicator is added; gradient boosting routes missing values
natively. This lets a model *use the fact* that a value is missing. It does **not** recover the
missing information, and if first-week surveys differ systematically from later ones, imputed
values may be unrepresentative. Using the missingness pattern is not a leak, because whether a
survey falls in a participant's first week is known at prediction time.

## 4. Redundant features
Pairs with |Spearman rho| >= 0.85 (`redundant_pairs.csv`): minutes asleep vs. minutes in bed
(0.97); sleep efficiency vs. minutes awake (-0.92/-0.93); and, among the new candidates, near
duplicates of existing features (see the screening table in `docs/improvement_plan.md`). The
baseline pairs are left in (the frozen baseline is not changed; L2 regularization shares weight
between them). Five of the ten candidate temporal features were removed by this unsupervised
redundancy screen before any comparison. **Correction (added later):** this screen was computed
on all development rows of both years *before* splitting into folds, so it saw the outer
validation folds (no labels were used). The comparison was re-run with the screen fitted inside
every training fold; see `docs/improvement_results.md`, section "Correction".

## 5. Training vs. grouped validation
Logistic regression (balanced), baseline 21 features, mean over 5 folds:

| C (regularization: smaller = stronger) | Y2 train BA | Y2 validation BA | Y3 train BA | Y3 validation BA |
|---|---:|---:|---:|---:|
| 0.001 | 0.612 | 0.544 | 0.640 | 0.532 |
| 0.01 (frozen) | 0.617 | 0.547 | 0.653 | 0.524 |
| 1 | 0.630 | 0.542 | 0.673 | 0.548 |
| 100 | 0.634 | 0.529 | 0.678 | 0.543 |
| Gradient-boosting probe (depth 3, 300 trees) | **0.951** | 0.523 | **0.975** | **0.491** |

* Logistic regression fits **its own training data only weakly** (about 0.61-0.68), and
  loosening regularization 100,000-fold barely changes that. Validation stays around 0.52-0.55
  for every C. This suggests that overfitting is not the main limit for the linear model,
  although we did not test that formally.
* A flexible boosting model fits its training data almost perfectly (about 0.95-0.98) but is
  at chance on new participants. One plausible explanation is that it learns patterns specific
  to the training participants; we did not test this directly.

## 6. Learning curves (participant subsets, all weeks of a person kept together)
`figures/learning_curves.png`: with 25% -> 100% of training participants, LR validation BA
moves within 0.52-0.55 (Year 2: 0.530 -> 0.547; Year 3: 0.528 -> 0.524) with no clear upward
trend. Training BA falls toward it (0.69 -> 0.62; 0.73 -> 0.65). The boosting probe stays
near 0.50 on validation at every size. **Within the range we could test** (about 26-134
training participants), adding participants did not clearly improve validation performance.
This does not show that a much larger sample would not help; with 5 folds and these sizes,
only a large improvement would have been visible.

## 7. Predicted-positive rates (frozen LR spec, threshold 0.5)
The model flags 29-49% of validation weeks against a prevalence of 11-27%
(`predicted_positive_rate.csv`). Class weighting moves the 0.5 threshold toward recall, so
precision is low by construction. This matches the Year 4 result (precision 0.23).

## 8. Stability of feature-label relationships across years
Univariate ROC-AUC of each feature (descriptive, `univariate_auc.csv`): the strongest single
feature reaches |AUC - 0.5| of 0.08 (Year 2) and 0.12 (Year 3). **9 of the 21 baseline
features point in opposite directions in the two years**, although for most of those 9 both
AUCs are close to 0.5 (within about 0.04), so the flip may be noise. Phone use is the clearest case: in
Year 2 more daily unlocks go with elevated weeks (AUC 0.58), in Year 3 fewer (0.44). Year 3 is
the 2020 cohort (pandemic period), so this may reflect changed routines, but that is untested.
Night-to-night variability of sleep is the most consistent signal (0.55 / 0.62).

## 9. What the evidence suggests
* **Overfitting does not look like the main limit** for the linear model: its
  train-validation gap is moderate (about 0.07-0.14), and changing regularization strength
  barely changes validation performance.
* **Adding model capacity did not help either:** a far more flexible model fits the training
  data almost perfectly and still does not validate, so in these experiments extra capacity
  did not find structure that transfers to new participants.
* The evidence is **most consistent with limited and unstable predictive information** in
  these 14-day summaries for distinguishing *new* students. Signs: weak univariate effects,
  some effects that change direction between years, no clear learning-curve trend in the
  tested range, and labels dominated by between-person differences. This is an interpretation,
  not a proven cause; other explanations (label noise, an unknown recall-window mismatch,
  device-use differences) were not separated.
* Uncertainty: 5 folds per year with 26-34 participants per fold give fold-to-fold spreads of
  about +-0.03-0.05 in balanced accuracy, so differences smaller than that are not reliable.

Implication for Step 2: a large gain is unlikely. The fair test is whether temporal *change*
features add anything consistent, and whether a regularized non-linear model can use them.
