# One focused attempt to improve the model: plain-English summary

*Development work only: Year 2 training students and Year 3 students, each checked separately.
No Year 4 data and no Year 2 held-out test students were used. Details:
`docs/improvement_diagnostics.md`, `docs/improvement_plan.md`, `docs/improvement_results.md`.*

## Bottom line
We tried better time-based features and a more flexible model (gradient boosting). **Neither
helped consistently.** Using a rule written down before running, we keep the original
logistic-regression baseline. Its completed Year 4 result (balanced accuracy 0.550,
precision 0.231, recall 0.382) stands unchanged.

## 1. Why performance may be limited (what the diagnostics showed)
* **The simple model is not just overfitting.** Logistic regression scores only about 0.62-0.68
  balanced accuracy even on its own training students and about 0.52-0.55 on new ones. Making
  it more or less flexible changed little.
* **A flexible model fits training students closely but does not transfer.** Gradient
  boosting scored about 0.95 on training students and about 0.50 (chance) on new students. A
  plausible reason is that it picks up student-specific patterns (not directly tested).
* **No clear gain from more students in the range we could test.** Learning curves (training
  on 25% -> 100% of the available students) stayed around 0.52-0.55 on new students. That
  does not tell us what a much larger dataset would do.
* **Most of the label is about who the student is.** 56-63% of the variation in "elevated
  week" is between students, and more than half the students are never elevated. Phone and
  Fitbit habits differ between people for many reasons besides mood.
* **Some relationships change between years.** 9 of the 21 features point in opposite
  directions in Year 2 vs. Year 3, though most of those are weak (close to chance) in both. Example: more phone unlocks went with elevated weeks in 2019 but with
  non-elevated weeks in 2020 (the pandemic year; that explanation is untested).
* Data checks passed: every window ends the day before the survey, labels are unique per
  student and date, and the examples rebuild identically from the raw files. We also found
  that GLOBEM's ready-made 14-day Fitbit summaries are missing in nearly every student's first
  survey week (Year 2). The models fill them with a training-fold median and add a "was
  missing" flag. That lets a model use the missing pattern but does not recover the lost
  information.

Our reading (an interpretation, not a proven cause): the evidence fits best with **limited
information in these 14-day summaries about new students**, rather than a pipeline bug or poor
tuning. Label noise and the unknown survey recall window could also contribute.

## 2. What we changed and why
* **Time-based features (configuration B).** Using only verified daily measurements we
  computed 10 candidates, then **removed 5 that were near-copies of existing features**
  (correlation >= 0.85; checked without looking at labels). *Correction:* that check was first
  done on all students before splitting into folds; we re-ran it inside each training fold. It
  kept the same 5 features, and the conclusion did not change (numbers below are from the
  corrected run). We kept: change in sleep and in
  steps between the last week and the week before, day-to-day spread of phone unlocks, and the
  change in how often each device recorded data (a drop in wearing or using a device). The
  idea: a *recent change* might matter more than a 14-day average.
* **Gradient boosting (configurations C and D).** It can capture non-linear effects and
  interactions that logistic regression cannot, and it handles missing values itself. We used
  a small grid of 8 settings with shallow trees, because the diagnostics showed how closely it
  fits its training students.
* **Fair testing:** the same participant-grouped folds for all four configurations, a student's
  weeks never split between training and validation, all preprocessing learned inside the
  training folds, threshold 0.5. Settings were tuned in an *inner* split of the training
  students only, then scored once on the *outer* held-out fold (nested cross-validation).

## 3. Did it help? (balanced accuracy on held-out folds; 0.50 = guessing)
| | Year 2 | Year 3 |
|---|---:|---:|
| A: baseline (logistic regression) | 0.539 | 0.516 |
| B: + time-based features | 0.540 | 0.520 |
| C: gradient boosting | 0.511 | 0.497 |
| D: gradient boosting + time-based features | 0.503 | 0.526 |

* B vs. A: +0.001 and +0.004. That is too small to matter, and better in only 3 of 5 and 2 of 5
  folds. Average precision rose very slightly (+0.015, +0.006), within noise.
* C and D: no better, and usually worse, than A. Average precision was lower in both years.
* Our pre-set rule required +0.02 in both years, in at least 4 of 5 folds, without losing
  average precision. **Nothing passed, so we keep the simpler baseline.**

## 4. What remains uncertain
* Each year has only 5 folds of 26-34 students. Differences under about 0.03-0.05 cannot be
  told apart from noise, in either direction.
* Even the choice of settings is noisy: different folds picked very different regularization
  strengths.
* Labels are self-reported screening answers with an inferred cut-off and an undocumented
  recall period.
* We did not try other data sources (location was tested earlier and did not help) or other
  label definitions. That was out of scope for this round.
* These are development scores on students already used to build the baseline. They are not
  independent test results.

## 5. Why the Year 4 result still belongs to the original frozen model
The Year 4 evaluation was run once, with a pipeline frozen (and hash-checked) *before* anyone
saw Year 4. Nothing from this round was applied to Year 4. Because no new configuration beat
the baseline, there is no new model to evaluate. Re-running Year 4 with a model picked after
seeing its result would no longer be an honest one-shot test. The reported Year 4 numbers
(balanced accuracy 0.550, 95% CI 0.508-0.597; precision 0.231; recall 0.382) describe the
original frozen logistic regression only, as cross-year evaluation with possible returning
participants.
