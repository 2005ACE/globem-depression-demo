# Methods record (Year 2 baseline)

Every design decision, the evidence behind it, and where it differs from the GLOBEM paper.
All numbers come from completed runs (`reports/tables/`, `reports/runs/`).

Evidence labels used below:

* **[Documented]**: stated in the GLOBEM paper (arXiv:2211.02733), PhysioNet page, or GitHub README.
* **[Inferred]**: concluded from our own aggregate checks of the data (`src/audit.py`); not stated by the authors. Could be wrong.
* **[Choice]**: a design decision made in this project.
* **[Unknown]**: we looked and could not find or verify it.

## 1. What the sources say vs. what we inferred

### Labels
| Item | Status | Detail |
|---|---|---|
| `dep` definition | [Documented] | Binary "at least mild" label: PHQ-4 > 2 for weekly EMA, BDI-II > 13 for the end-of-term survey. The paper: "We use the overall PHQ-4 score". |
| `dep` = PHQ-4 total > 2 in the file | [Inferred] confirms documentation | `dep == (phq4 > 2)` on 100% of rows with a PHQ-4 total (Years 2-4). |
| PHQ-4 composition | [Documented] | PHQ-4 has an anxiety sub-scale and a depression sub-scale (each 0-6; total 0-12). So `dep` mixes anxiety and depression. |
| `dep_weekly_subscale` is the depression sub-scale label | [Documented] | Paper appendix / PhysioNet v1.1 changelog; the paper recommends it "for a stricter focus on depression". |
| **Sub-scale cut-off (>= 3)** | **[Inferred]** | Not documented. From `audit_subscale_vs_phq4_total.csv`: never positive when PHQ-4 total <= 2; positive in a few rows with total = 3 (possible only if depression = 3, anxiety = 0); always positive when total >= 9 (forces depression >= 3). This matches the standard PHQ-2 cut-off of 3, but the authors do not state it. |
| `dep_weekly.csv` also holds end-of-term BDI-II rows | [Documented] that the file "combin[es] post and EMA surveys"; counts [Inferred] | Year 2: 203 BDI-II-only rows. All 12 duplicate (pid, date) pairs are a PHQ-4 row plus a BDI-II row on the same date. |
| Year 1 labels are model-generated | [Documented] | Year 1 had no PHQ-4. A depth-2 decision tree trained on Year 2 maps two PANAS items to the PHQ-4-total label (reported 74.5% accuracy) and was applied to Year 1. |
| **PHQ-4 recall period in GLOBEM's weekly EMA** | **[Unknown]** | Not stated in the paper, PhysioNet page, or README. The standard PHQ-4 asks about "the last 2 weeks", but we could not confirm whether GLOBEM kept or changed that wording for weekly use. |
| Survey timing | [Documented]: dates shifted by whole weeks, day-of-week kept. [Inferred]: Year 2 surveys are mostly Sunday (1,659) and Thursday (382). [Unknown]: time of day (not released). | |

### Features
| Item | Status | Detail |
|---|---|---|
| Feature naming, segments, units | [Documented] | `[type]:[feature][version]:[segment]`; screen durations in minutes, etc. |
| `14dhist` = "14-day history (calculated daily)" | [Documented] | Window boundaries **not** documented. |
| `14dhist` on date d covers days [d-13, d] (includes d) | [Inferred] | Steps (mean, max) and sleep (sum, count) recomputed from daily values match exactly (rate 1.000). |
| **Screen `14dhist` timing** | **[Inferred] partial / [Unknown]** | Screen summaries do **not** equal window aggregates of daily values: total screen time matches in 87.5% of windows, unlock counts in 12.7%, longest session in 82.6% (`audit_screen_14dhist_check.csv`). Counts/totals are never larger than the daily sums, and the longest session is often longer than any day's, which suggests sessions are taken from raw data across the window without splitting at midnight. But the longest session is also sometimes shorter than a daily maximum, which this does not explain. Missing days do not explain the mismatch either (unlock counts match even less often when all 14 days are observed: 8% vs 29%). How sessions at the window's end are handled (e.g. one running from the cutoff day into the survey day) cannot be verified. |
| `_norm` uses each participant's whole study period | [Documented] formula (median, 5-95 range per participant); period [Inferred] | Matches the whole-period version on 99.85-99.99% of rows vs 1.7-2.6% for a past-only version. Uses future data -> excluded. `_dis` (per-participant tertiles) presumed to share the issue -> excluded. |
| `rapids.csv` = union of the 7 modality files | [Documented] "complete feature file"; exact duplication [Inferred] | Every modality column is in `rapids.csv` with identical values; no extra columns. Not used. |
| Feature rows | [Inferred] | One row per participant-day, 97 consecutive days each, (pid, date) unique; days without data are missing (not zero). |
| Participant IDs across years | [Documented]: returning participants exist (e.g. 23 Year 2 participants were in Year 1). [Inferred]: no pid string appears in two years, so IDs cannot be linked. | |

## 2. Task definition [Choice]

* **Unit:** one example per (participant, weekly PHQ-4 survey) in Year 2.
* **Primary target:** `dep_weekly_subscale` (depression sub-scale; cut-off inferred as >= 3).
  **Secondary target:** `dep` (PHQ-4 total > 2), for comparability with the GLOBEM benchmark.
* **Behavior window:** the 14 calendar days before the survey date, [survey-14, survey-1].
  Built from the provided `14dhist` row at cutoff = survey date - 1 (plus our own statistics
  from daily values over the same days). The survey day is excluded because response times
  are unknown.
* **What the task is:** estimating **survey-reported symptoms from the preceding 14 days of
  behavior**. We do not claim that this window matches the questionnaire's recall period,
  because the EMA wording is unverified. It is not a forecast of future symptoms either:
  the label comes from the survey immediately after the window.

### Differences from the GLOBEM paper
| Paper | This project | Reason |
|---|---|---|
| Label = PHQ-4 total > 2 | Primary = depression sub-scale; total = secondary | The total mixes anxiety and depression. |
| 28-day feature matrix; baseline ML uses the label-day vector (window includes the survey day) | 14 days ending the day before the survey | Our proposed window; avoids same-day leakage. |
| Years 1-4, including Year 1 model-generated labels | Year 2 only | First baseline; Year 1 labels are not measurements. |
| Several cross-dataset setups | Unseen participants within Year 2 | Our question is generalization to new people. |
| `_norm` features available and commonly used | Raw only | `_norm` uses each person's whole study period. |

## 3. Exclusions (Year 2)

| Step | Examples | Participants |
|---|---:|---:|
| `dep_weekly.csv` rows | 2,256 | 218 |
| keep weekly PHQ-4 rows (drop end-term BDI-II rows) | 2,051 | 218 |
| drop rows with missing depression sub-scale label (never imputed) | 2,034 | 218 |
| has any feature data in the window | 2,030 | 218 |
| coverage rule (below) | **1,688** | **211** |

Final: median 9 examples per participant; prevalence 17.7% (sub-scale), 51.4% (total); 91
of 211 participants have at least one elevated week.

**Coverage rule [Choice], fixed before any model was trained:** keep an example if >= 7 of
14 days have Fitbit data (sleep or steps) **and** >= 7 days have phone screen data.
Trade-off: stricter -> cleaner features but fewer examples and a bias toward consistent
device users (who may differ in mood); looser -> more people but features from very few
days. Remaining gaps: training-fold median imputation plus missingness indicators.

## 4. Features and feature sets

All candidate features are defined in `docs/feature_definitions.md` (23 in total). The
examples file holds all of them; each run selects a named feature set
(`FEATURE_SETS` in `src/build_dataset.py`):

| Feature set | Features | Status |
|---|---|---|
| `v1_all_features` | 23 | **Exploratory.** First analysis. Its test results were inspected before the screen-summary timing problem was found. Kept unchanged for transparency. |
| `v2_primary` | 21: sleep, steps and daily phone-screen features. Drops **only** `unlock_session_mean_min` and `unlock_session_std_min`, the two screen `14dhist` summaries | **Primary analysis definition.** Model selection uses CV on training participants only. Its **test results are exploratory**, because the same 43 test participants had already been inspected in v1. |

The other screen features in v2 (daily screen minutes, unlocks, night-time minutes, their
spread and trend) are computed by us from the daily `allday`/`night` segments. Their day
boundaries are [Documented] (allday = 12am-11:59pm, night = 12am-6am). A residual
[Unknown] remains: how a session that crosses midnight is assigned to days. The provided
`allday` value equals the sum of the four day-part values on 95.7% of days.

Other feature choices [Choice]: clock-time features (bedtime, wake time, first phone use)
are left out because clock times wrap around midnight. Window *totals* are replaced by
per-day means because totals mostly measure how many days were recorded. Missing-data
fraction is not added separately because it equals 1 - coverage.

## 5. Split and cross-validation [Choice]

* `StratifiedGroupKFold(5, shuffle=True, random_state=42)` grouped by participant and
  stratified by the primary target; one fold = held-out test set.
* Test: 43 participants (20.4%), 343 examples, 60 positive (17.5%). Train: 168
  participants, 1,345 examples, 238 positive (17.7%).
* Inner CV: 5 participant-grouped folds (32-35 participants, 35-57 positive examples each).
* The split was created once, saved locally (`outputs/split_INS-W_2.json`, contains IDs),
  and never changed. Assertions check for participant overlap between train and test and
  across CV folds.

## 6. Preprocessing (fitted inside each training fold)

Infinities -> missing; drop features that are > 50% missing or constant **in the training
fold**; median imputation with missingness indicators; standardization (logistic regression
only). In the final v2 fits, all 21 features were kept and 14 indicators were added
(35 model columns).

## 7. Models and selected hyperparameters

`GridSearchCV`, participant-grouped folds, refit on balanced accuracy. Logistic
regression: L2, lbfgs, max_iter 5000, C in {0.01, 0.1, 1, 10} x class_weight in {None,
balanced}. Random forest: 300 trees, max_depth in {5, 10, None} x min_samples_leaf in
{2, 5, 10} x class_weight in {None, balanced}. Dummy: always predicts the training
prevalence. Threshold fixed at 0.5; no threshold tuning.

| Feature set | Target | Logistic regression best | Random forest best | Selected by CV |
|---|---|---|---|---|
| v2_primary | sub-scale | C = 0.01, balanced | depth 10, leaf 10, balanced | Logistic regression |
| v2_primary | total | C = 10, balanced | depth None, leaf 2, balanced | Logistic regression |
| v1_all_features | sub-scale | C = 1, balanced | depth 5, leaf 10, balanced | Logistic regression |
| v1_all_features | total | C = 0.01, balanced | depth 5, leaf 5, balanced | Random forest |

Logistic regression converged in 9-25 iterations. The `iprint` warning is a harmless
SciPy/scikit-learn version message.

## 8. Uncertainty

Test 95% CIs come from 1,000 participant-level bootstrap resamples (resample the 43 test
participants, keep all of each one's weeks; 2.5-97.5 percentiles). CV results are reported
as mean +- SD over the 5 folds.

## 9. Open items

* PHQ-4 recall wording in GLOBEM's weekly EMA [Unknown].
* Sub-scale cut-off [Inferred], not documented.
* Screen `14dhist` window-edge handling [Unknown] (excluded from v2).
* Because the test set has now been inspected twice, a genuinely confirmatory estimate
  would need data not yet used (e.g. a different year), with the caveat below.
* Location and other modalities; Years 2-3 -> Year 4. IDs do not link across years, so a
  cross-year test **cannot guarantee unseen participants**. Per the paper's Table 3, 66
  Year 3 participants had also taken part in Year 2, and most of Year 4's returning
  participants had been in Year 2 and/or 3.

## 10. Later work
Location comparison (CV only): `docs/location_cv_results.md`. Cross-year evaluation (Years 2-3 -> Year 4, run once): `docs/cross_year_protocol.md` and `reports/results_summary.md`.
