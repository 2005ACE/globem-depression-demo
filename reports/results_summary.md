# Results summary (plain English, for the presentation)

*All numbers come from completed runs. GLOBEM Year 2 only. This is a research
classification exercise, not a diagnostic tool.*

> **Read this first:** every held-out test number below is **exploratory**. The first
> analysis (v1) was scored on the test set. We then found a timing problem with two screen
> summary features and re-ran without them (v2) on the **same** test students. v2 still
> includes the daily screen features; only those two summaries were removed. Because we had
> already seen those students' results, v2's test numbers cannot count as an untouched,
> confirmatory test. The cross-validation numbers were used to choose models; test numbers
> were never used to choose anything.

## The question
Can phone and Fitbit behavior from the 14 days **before** a weekly survey (sleep, steps,
screen use) estimate whether a student reports elevated depressive symptoms on that survey?

We do **not** claim that this 14-day window matches the period the survey asks about.
GLOBEM does not document the wording of its weekly questionnaire, so the recall period is
unknown.

## What we predicted
* **Main label:** the two depression questions of the weekly PHQ-4, counted as "elevated"
  when their score is 3 or more. The dataset does not document this cut-off; we
  **inferred** it from the data, and it matches the standard PHQ-2 cut-off. 17.7% of weeks
  are elevated.
* **Secondary label:** the dataset's ready-made `dep` label = full PHQ-4 > 2. It is
  **documented** and mixes two anxiety questions with two depression questions (51.4% of
  weeks).

## Data used
1,688 weekly surveys from 211 students. Each survey is matched to the 14 days before the
survey day (the survey day itself is left out). Main analysis (v2, which keeps the daily
screen features and drops only two unverified screen summaries): 21 features covering
sleep (duration, efficiency, time awake, night-to-night spread, trend), activity (daily
steps, variability, trend, sitting/active bout length), phone use (daily screen minutes,
unlocks, night-time use, spread, trend), and how many days each sensor recorded.

**Why two screen summary features were dropped (v1 -> v2; daily screen features kept):** the dataset's ready-made 14-day screen
summaries (average and spread of phone-session length) don't add up from the daily screen
values. For example, total screen time matches in only 87% of windows. We could not verify
whether these summaries include part of the survey day, so they are left out of the main
analysis.

## How we tested it
* 43 students (20%) were set aside as a **test set** before any model was trained. The other
  168 students were used to pick models with 5-fold cross-validation, always keeping all of
  a student's weeks in the same fold.
* Why: a student's weeks look alike. If the same student were in training and test, the
  model could recognize the *person* instead of learning a general pattern.
* Main metric: **balanced accuracy** (the average of the hit rate on elevated weeks and on
  non-elevated weeks). 0.50 = guessing.
* Test uncertainty: 95% intervals from resampling whole students, not individual weeks.

## Main result (v2, depression questions)

| Model | Cross-validation (168 training students) | Test, exploratory (43 students) |
|---|---|---|
| Dummy (always "not elevated") | 0.50 | 0.50 |
| **Logistic regression** (chosen by CV) | 0.547 ± 0.031 | **0.537** (95% CI 0.43 - 0.65) |
| Random forest | 0.517 ± 0.004 | 0.526 (0.46 - 0.61) |

Logistic regression on the test set:
* ROC-AUC 0.59 (95% CI 0.45 - 0.72); average precision 0.22 vs. 0.175 by chance.
* Caught 32 of the 60 elevated weeks (recall 0.53, CI 0.31 - 0.76).
* **Precision is low:** only about 1 in 5 "elevated" flags was correct (0.20, CI 0.09 - 0.32),
  with 130 false alarms among 283 non-elevated weeks.

**Why accuracy alone misleads:** the dummy model that always says "not elevated" scores
**82.5% accuracy** on the test set while finding zero elevated weeks. Logistic regression's
accuracy is only 53.9%, yet it is the only one that finds any elevated weeks at a useful
rate.

## Earlier analysis (v1, all 23 features, also exploratory)
Logistic regression: CV 0.553 ± 0.033; test 0.585 (95% CI 0.48 - 0.69), ROC-AUC 0.60,
precision 0.23, recall 0.58. Removing the two screen summaries lowered test balanced
accuracy from 0.585 to 0.537. With intervals this wide, the difference is not meaningful
in either direction.

## Secondary label (full PHQ-4: depression + anxiety)
Cross-validation looked slightly better (balanced accuracy about 0.58, AUC about 0.60), but on
the test students both models were **at chance or below** (v2: logistic regression 0.449,
CI 0.37 - 0.54; random forest 0.490, CI 0.41 - 0.57; v1 similar). What looked like signal in
CV did not carry over to the 43 test students.

## What this means
* The signal is **weak**. Every 95% interval for test balanced accuracy includes 0.50, so
  with 43 test students we **cannot show** that the models beat guessing on new students.
* CV results are slightly above chance (about 0.55), so there may be a small signal. It is
  too small to detect reliably with this design.
* This is in line with the GLOBEM paper's message that depression detection from these
  sensors is hard and generalizes poorly. Their setup differs (label, window, evaluation), so
  the numbers are not directly comparable.
* The random forest did not beat logistic regression.

## Patterns (associations in training data, not causes)
Weeks with elevated depressive symptoms tended to come with **more night-to-night variation
in sleep duration**, **lower sleep efficiency / more time awake in bed**, **more phone unlocks
per day**, and more variable daily screen time. All effects are small (about 0.2-0.3 standard
deviations). Sleep efficiency and time awake are almost the same measurement (correlation
-0.97), so a model can split weight between them unpredictably. None of this shows that
behavior causes symptoms, or the reverse.

## Limitations
* Labels are self-reported screening questions, not diagnoses. The depression cut-off is
  inferred, and the questionnaire's recall period is undocumented.
* High missingness. We required >= 7 of 14 days per data source, which removed 17% of
  surveys and may favor consistent device users.
* Overlapping 14-day windows and about 9 surveys per student. We handled this with
  student-level splits and student-level bootstrap.
* Small test set (43 students) -> wide intervals. All test results are exploratory because
  the test set was inspected more than once.
* One university. Student IDs are not linked across years, so the Year 2-3 -> Year 4
  evaluation (below) could not guarantee the test students are new.

## Follow-up: does location data help? (cross-validation only)
Using only the 168 training students and the same 5 folds, we added four location inputs
(daily distance travelled, how spread out locations were, moving vs. still time, and
location coverage). Location features that depend on a "home" or "significant places"
learned from a student's whole study period were left out, because they could use future
data. Result: **no improvement**. Balanced accuracy was unchanged (sleep + activity: 0.520
with and without location), and average precision dropped in every fold for logistic
regression. The selected pipeline stayed the same as the baseline (v2 features, i.e. sleep,
steps and daily screen features, with logistic regression). The test set was not used. Details: `docs/location_cv_results.md`.

## Cross-year evaluation: Year 4 (run once, following the frozen protocol)

**What this is:** the frozen pipeline was trained on Years 2-3 (2019-2020 cohorts) with no
re-tuning, then applied once to Year 4 (2021). It used the v2 features (sleep, steps and
daily phone-screen features; only the two unverified screen summaries are excluded),
logistic regression (C = 0.01, balanced), the 50% coverage rule and threshold 0.5. This is
**cross-year evaluation with possible returning participants**. The paper's overlap counts
suggest about 58% of Year 4 students also took part in Year 2 or 3, and IDs cannot be
matched across years. The model may therefore have been trained on earlier data from some of
the same people, and the result **cannot be read as performance on unseen people**.

**Data:** 195 Year 4 students with weekly surveys -> 1,975 weekly PHQ-4 rows -> 1,970 with a
depression label -> 1,968 after removing one ambiguous duplicate record (protocol amendment
1, made before any result was computed) -> 1,966 with any sensor data -> **1,616 examples
from 190 students** after the coverage rule (18% of examples with data removed). 18.1% of
the eligible weeks are elevated (main label); 44.1% for the full PHQ-4.

| Main label (depression questions) | Frozen logistic regression | Dummy baseline (same examples) |
|---|---|---|
| Balanced accuracy | **0.550** (95% CI 0.508 - 0.597) | 0.500 |
| ROC-AUC | 0.573 (0.502 - 0.641) | 0.500 |
| Average precision (chance = 0.181) | 0.206 (0.159 - 0.260) | 0.181 |
| Precision (elevated) | 0.231 (0.170 - 0.298) | 0 (never predicts elevated) |
| Recall (elevated) | 0.382 (0.294 - 0.471) | 0 |
| F1 (elevated) | 0.288 (0.224 - 0.355) | 0 |
| Accuracy | 0.657 | 0.819 |
| Confusion matrix (TN / FP / FN / TP) | 950 / 373 / 181 / 112 | 1,323 / 0 / 293 / 0 |

95% CIs: 1,000 bootstrap resamples of Year 4 students.

**Reading it honestly:**
* By the rule fixed in the protocol, the main result is **above chance in this cross-year
  setting**: the CI's lower bound (0.508) is above 0.50. The margin is small, and ROC-AUC's
  lower bound (0.502) is barely above chance.
* It is **not useful for flagging individuals**. The model caught 112 of 293 elevated weeks
  (38%) and missed 181. About 3 in 4 of its "elevated" flags were wrong (373 false alarms vs.
  112 correct). The always-"not elevated" dummy has higher accuracy (82%), again showing why
  accuracy is misleading here.
* The returning-participant overlap limits what this says about new people. We cannot
  separate performance on returning students from performance on first-time students. The
  bootstrap describes uncertainty over Year 4 students as sampled; how the overlap would
  change that uncertainty has not been established.
* The Year 2 within-year test results (exploratory) and this cross-year result use different
  training data and test cohorts, so they are not directly comparable.

**Secondary label (full PHQ-4 > 2):** balanced accuracy 0.559 (0.525 - 0.594), ROC-AUC 0.591
(0.543 - 0.639), average precision 0.515 vs. 0.441 chance, precision 0.529, recall 0.401;
the dummy scores 0.500. This is also modestly above chance cross-year, unlike the
(exploratory) Year 2 within-year test, where it was at chance. We have not investigated
why. Possible factors include more training data (Years 2-3), returning participants, and
cohort differences. These are untested explanations.

Full table: `reports/runs/cross_year/cross_year_results.csv`; exclusions:
`reports/runs/cross_year/exclusions_INS-W_4.csv`; protocol and amendment:
`docs/cross_year_protocol.md`.

## Improvement attempt (development data only, after the Year 4 evaluation)
One focused attempt using Year 2 training students and Year 3 students (validated separately;
no Year 4, no Year 2 test students). We added 5 time-based features (recent-week vs. prior-week
change in sleep, steps and device wear/use; spread of daily unlocks) and tried gradient
boosting. Nested participant-grouped CV, balanced accuracy, Year 2 / Year 3: baseline 0.539 /
0.516; + time-based features 0.540 / 0.520; boosting 0.511 / 0.497; boosting + time-based
0.503 / 0.526 (corrected run, with the redundancy screen fitted inside each training fold; the
first run had fitted it before splitting, see `docs/improvement_results.md`). **No consistent
improvement**, so the baseline is kept by the pre-set rule. Our interpretation of the
diagnostics: the features seem to carry limited and partly year-dependent information; we did
not find evidence that tuning or overfitting of the linear model is the main limit. The Year 4 result above still belongs to
the original frozen model. Details: `reports/improvement_presentation_summary.md`.
