# Code walkthrough (plain language)

This walks through the real files in `src/` in the order the data flows. The excerpts are
copied from the code (sometimes shortened, marked `...`). Examples use **made-up** values,
never participant records.

```
raw GLOBEM CSVs --audit.py--> checks
      |
build_dataset.py: labels -> 14-day window -> features -> coverage rule -> outputs/examples_*.parquet
      |
split.py: 20% of participants -> test; rest -> 5 participant folds
      |
train.py: Pipeline(preprocess + model) x GridSearchCV on the folds -> selected model
      |
evaluate.py: score once on the test participants + participant bootstrap CIs
      |
cross_year_eval.py: freeze on Years 2-3 -> evaluate Year 4 once
improve_compare.py: nested CV comparison on development data only
```

---

## 1. Loading and inspecting data (`common.py`, `audit.py`)

`load_config` reads `config.yaml` (or the file named in `$GLOBEM_CONFIG`) and turns relative
folders into absolute paths. It also protects the committed results:

```python
def load_config(path=None, writes=None):
    path = Path(path) if path else Path(os.environ.get("GLOBEM_CONFIG", PROJECT_ROOT / "config.yaml"))
    ...
    cfg["data_root"] = str(Path(os.environ.get("GLOBEM_DATA_ROOT", cfg["data_root"])).expanduser())
    ...
    elif writes and ORIGINAL_RECORD.exists() and os.environ.get("GLOBEM_ALLOW_OVERWRITE") != "1":
        raise SystemExit(f"{writes}: refusing to write into the original results ...")
```
*Why:* the dataset path differs per computer, and the original results must not be
overwritten by accident.

The feature files are very wide (up to ~1,100 columns), so we read only the columns we need:

```python
def read_csv_cols(path, cols):
    df = pd.read_csv(path, usecols=cols)
    df["date"] = pd.to_datetime(df["date"])
    return df
```

GLOBEM column names look like `f_steps:fitbit_steps_summary_rapids_avgsumsteps:14dhist`:
`[type]:[feature][version]:[time segment]`. The version is empty (raw), `_norm` or `_dis`.

`audit.py` checks things **before** we trust them. The key function tests which window a
rolling summary covers:

```python
def window_agg(x, lo, hi, how):
    stacked = pd.concat([x.shift(k) for k in range(hi, lo + 1)], axis=1)
    ...
```
*Synthetic example:* if daily steps are 1, 2, ..., 20 and the provided `14dhist` mean on day 20
equals the mean of days 7..20, the window is [t-13, t] (it includes day t). The audit found a
match on 100% of rows for that hypothesis (`reports/tables/audit_14dhist_window_check.csv`).
Other checks: `verify_norm` (does `_norm` use future data? yes, so it is never used),
`verify_rapids_duplication` (`rapids.csv` = union of the modality files), and
`verify_screen_aggregation` (why two screen summaries could not be verified).

## 2. Constructing the target and excluding incompatible surveys (`build_dataset.load_labels`)

```python
d = d[d["phq4"].notna()].copy()                      # keep weekly PHQ-4 rows only
to_bool = {True: 1, False: 0, "True": 1, "False": 0}
d["y_dep_subscale"] = d["dep_weekly_subscale"].map(to_bool)   # primary label
d["y_phq4_total"] = d["dep"].map(to_bool)                     # secondary label
d = d[d["y_dep_subscale"].notna()].copy()             # never impute targets
dup = d.duplicated(["pid", "date"], keep=False)       # amendment 1
if dup.any():
    d = d[~dup].copy()
...
d["cutoff_date"] = d["survey_date"] - pd.Timedelta(days=1)
```
* `dep_weekly.csv` also contains end-of-term **BDI-II** rows (a different questionnaire). They
  have no PHQ-4 total, so `phq4.notna()` drops them.
* We never guess a missing label; such rows are removed.
* If one person has two different PHQ-4 records on the same date, we cannot tell which is
  right, so both are dropped. This happened once, in Year 4, and the rule was added before any
  Year 4 result existed.
* `log` records how many rows and participants are left after each step. That becomes the
  exclusion tables (`exclusions_INS-W_*.csv`).

## 3. Aligning sensor windows with surveys (`window_stats`, `build`)

A survey has a date but no time, so the student might answer in the morning. Behavior
recorded on the survey day could happen *after* the answer. We therefore stop the day before:

```
survey date S          cutoff c = S - 1        window = [c-13, c] = [S-14, S-1]
day:  S-14 ... S-8 | S-7 ... S-1 | S
      ^-- prior week  ^-- recent week   (excluded)
```

Two kinds of features use this same window:
1. **Provided summaries**: the GLOBEM `14dhist` value on the cutoff date (which covers
   [c-13, c]), joined by participant and date:
   ```python
   X = X.merge(hist, on=["pid", "cutoff_date"], how="left", validate="one_to_one")
   ```
   `validate="one_to_one"` makes pandas raise an error if a survey would match two feature
   rows. That would mean duplicated data.
2. **Our statistics from daily values**:
   ```python
   days = pd.date_range(start, row.cutoff_date)               # the 14 calendar days
   w = g.reindex(days)                                         # missing days become NaN
   assert w.index.max() <= row.cutoff_date < row.survey_date, "future-data leak"
   rec[f"coverage_{mod}"] = w[sig].notna().mean()
   ```
   `reindex` creates a row for every calendar day, so a day with no data stays *missing*
   (NaN). It is never filled with 0 steps. The `assert` stops the program if any day on or after
   the survey date could be used. `tests/test_pipeline_checks.py` checks this with synthetic data:
   with values 0, 1, 2, ... per day and a survey on day 20, the screen mean must be the mean of
   days 6..19 = 12.5.

Trend features use an ordinary least-squares slope, and only if at least 4 days are observed:
```python
def ols_slope(y):
    x = np.arange(len(y), dtype=float); m = ~np.isnan(y)
    if m.sum() < MIN_DAYS_FOR_SPREAD: return np.nan
    xm = x[m] - x[m].mean()
    return float((xm * (y[m] - y[m].mean())).sum() / (xm ** 2).sum())
```
*Synthetic example:* sleep minutes 400, 410, NaN, 430, 440 -> slope = +10 minutes per day.

**Coverage rule** (decided before modeling): keep a survey only if at least 7 of the 14 days
have Fitbit data and at least 7 have phone data:
```python
fitbit_ok = df[["coverage_sleep", "coverage_steps"]].max(axis=1) >= min_cov
phone_ok = df["coverage_screen"] >= min_cov
df = df[fitbit_ok & phone_ok]
```

## 4. Creating and selecting features (`build_dataset.FEATURE_SETS`, `temporal_features.py`)

Feature sets are explicit lists, so every run says exactly which inputs it used:
```python
UNVERIFIED_TIMING = ["unlock_session_mean_min", "unlock_session_std_min"]
V2 = [c for c in BASE_FEATURES if c not in UNVERIFIED_TIMING]      # 21 features
```
v1 used all 23. v2 drops the two provided screen summaries whose window edge could not be
verified, and keeps every daily screen feature.

The improvement round added candidate **time-based features** (`temporal_features.py`), for
example the recent week minus the prior week:
```python
def _recent_minus_prior(v):
    prior, recent = v[:HALF], v[HALF:]
    if np.isfinite(prior).sum() < 3 or np.isfinite(recent).sum() < 3:
        return np.nan
    return float(np.nanmean(recent) - np.nanmean(prior))
```
*Synthetic example:* steps 6,000 per day in the prior week and 4,500 in the recent week give
-1,500.

**Redundancy screen.** A new candidate is dropped if it is almost a copy (|Spearman rho| >= 0.85)
of a baseline feature. It must be learned from training data only, so it is a scikit-learn
transformer inside the pipeline:
```python
class CorrelationScreen(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        rho = pd.DataFrame(X).corr(method="spearman").to_numpy()
        keep = list(range(self.n_keep))                 # baseline columns always kept
        for j in range(self.n_keep, X.shape[1]):
            if np.all(np.nan_to_num(np.abs(rho[j, keep])) < self.limit):
                keep.append(j)
        ...
```
*Honest note:* the first version of this screen ran on all development data before splitting.
We found that and re-ran it inside the folds. The result did not change
(`docs/improvement_results.md`, "Correction").

## 5. Handling missing values (`preprocess.py`)

```python
def make_preprocessor(max_missing, scale):
    steps = [("inf_to_nan", FunctionTransformer(_inf_to_nan, ...)),
             ("drop_sparse_constant", DropSparseOrConstant(max_missing)),
             ("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return steps
```
* `DropSparseOrConstant` removes a feature if more than 50% of it is missing, or if it is
  constant, **in the training fold**.
* `SimpleImputer(strategy="median", add_indicator=True)` fills a gap with the training-fold
  median and adds a 0/1 column "was missing". *Synthetic example:* sleep efficiency values
  [90, NaN, 80] in training -> median 85 -> the NaN becomes 85 and `missing__sleep_efficiency` = 1.
* *Limitation:* this lets the model use the missing pattern, but it does not recover the
  missing information. If data are missing for reasons linked to mood, the imputed value can
  mislead.
* Gradient boosting (`improve_models.make_hgb`) skips imputation because it handles NaN natively.

All of these are steps in a `Pipeline`, so `fit` sees only training rows and `transform` applies
the same learned medians and scales to validation or test rows. That is how leakage is avoided.

## 6. Splitting by participant (`split.py`, `dev_common.py`)

```python
outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)   # 1/5 = 20%
train_idx, test_idx = next(outer.split(df, y, g))        # g = participant ID
...
inner = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
```
* **Group** = participant: all of a student's weeks go to the same side. Otherwise the model
  could recognize a person's habits in training and "find" the same person in validation.
* **Stratified** = each part gets a similar share of elevated weeks.
* The split is saved once (`outputs/split_INS-W_2.json`, which contains IDs, so it stays local)
  and reused. `assign` re-checks it every time:
  ```python
  assert not tr_p & te_p, "participant overlap between train and test"
  assert df.groupby("pid").cv_fold.nunique().max() == 1, "participant split across CV folds"
  ```
* Year 3 development folds (`dev_common.make_year3_folds`) use the same method. Years are
  validated separately because returning participants cannot be linked across years.

## 7. Building model pipelines (`train.model_specs`)

```python
"logistic_regression": (
    Pipeline(pre(True) + [("clf", LogisticRegression(penalty="l2", solver="lbfgs",
                                                      max_iter=5000, random_state=seed))]),
    {"clf__C": [0.01, 0.1, 1, 10], "clf__class_weight": [None, "balanced"]}),
"random_forest": (
    Pipeline(pre(False) + [("clf", RandomForestClassifier(n_estimators=300, ...))]),
    {"clf__max_depth": [5, 10, None], "clf__min_samples_leaf": [2, 5, 10],
     "clf__class_weight": [None, "balanced"]}),
```
* A dummy model that predicts the training prevalence is the floor to beat.
* Logistic regression gets scaling (needed for a fair L2 penalty); the forest does not.
* `class_weight="balanced"` up-weights the rare elevated weeks. Without it, a model at
  threshold 0.5 often predicts "not elevated" for everyone.

## 8. Hyperparameter search and regularization (`train.py`, `improve_compare.py`)

```python
gs = GridSearchCV(pipe, grid, scoring=SCORING, refit="balanced_accuracy",
                  cv=folds, n_jobs=cfg["n_jobs"], error_score="raise")
gs.fit(X, y)
```
* `cv=folds` passes our **participant** folds, so tuning never mixes a person across train and
  validation.
* `C` is the inverse regularization strength. A small C (0.01) means a strong L2 penalty, which
  pulls coefficients toward 0. That suits weak, noisy signals and correlated features (e.g.
  sleep efficiency vs. minutes awake, r = -0.97).
* **Nested CV** (`improve_compare.nested`): an inner 3-fold grouped search picks the settings
  on the outer-training participants only. The outer fold is scored once afterwards. The
  outer scores therefore estimate the whole procedure "tune + fit" without being used to tune.
  ```python
  inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(tr, y[tr], groups[tr]))
  gs = GridSearchCV(make(...), grid, scoring="balanced_accuracy", cv=inner, refit=True)
  gs.fit(X.iloc[tr], y[tr]); p_va = gs.predict_proba(X.iloc[va])[:, 1]
  ```

## 9. Evaluation and participant-bootstrap intervals (`evaluate.py`, `cross_year_eval.py`)

```python
def metrics(y, p, thr=THRESHOLD):          # THRESHOLD = 0.5
    yhat = (p >= thr).astype(int)
    return {"balanced_accuracy": balanced_accuracy_score(y, yhat),
            "precision": ..., "recall": ..., "f1": ...,
            "roc_auc": roc_auc_score(y, p), "average_precision": average_precision_score(y, p), ...}
```
* **Balanced accuracy** = (recall on elevated + recall on not-elevated) / 2. Guessing scores 0.5,
  even with 18% prevalence. Plain accuracy would reward always saying "not elevated" (82%).
* **ROC-AUC / average precision** use the probabilities (ranking quality). AP should be compared
  with the prevalence, its chance level.

```python
def participant_bootstrap(test, y, p, n, seed):
    rng = np.random.default_rng(seed)
    pids = test.pid.unique()
    idx_of = {q: np.where(test.pid.to_numpy() == q)[0] for q in pids}
    for _ in range(n):
        idx = np.concatenate([idx_of[q] for q in rng.choice(pids, size=len(pids), replace=True)])
        if len(np.unique(y[idx])) < 2: continue
        m = metrics(y[idx], p[idx]) ...
    return {k: (np.percentile(v, 2.5), np.percentile(v, 97.5)) ...}
```
*Why participants and not weeks:* weeks from one person are correlated. Resampling weeks
would pretend we have ~1,600 independent observations and give intervals that are too narrow.
*Synthetic example:* 3 students A (3 weeks), B (2), C (4). One resample might be {A, A, C}:
all of A's weeks twice plus all of C's weeks.

The Year 4 evaluation (`cross_year_eval.evaluate`) adds safeguards:
```python
if res_path.exists():
    raise SystemExit("Cross-year results already exist; the protocol allows a single evaluation.")
for key, m in rec["models"].items():
    assert sha256(mdir / f"{key}.joblib") == m["sha256"], f"frozen model changed: {key}"
```

---

## 15 likely instructor questions (with short answers)

1. **How do you know there is no leakage from the survey day or later?**
   Every window ends the day before the survey, and `window_stats` asserts it. The audit showed
   that a `14dhist` value covers [t-13, t], so we read it at t = survey-1. Unit tests check
   the cut-off with synthetic data.
2. **Why not split weeks randomly?**
   A student's weeks look alike. With a random split, the model could match a person's
   habits across train and test, and the score would be inflated. All splits and the bootstrap
   are by participant.
3. **Is preprocessing fitted on the test data?**
   No. Imputation, scaling and feature filtering are pipeline steps, refit inside every training
   fold. One exception was found later: the redundancy screen in the improvement round had been
   computed before splitting. I fixed it and re-ran, and the results did not change.
4. **Why is performance so weak?**
   The signal is small. Linear models reach about 0.62-0.68 even on their training data. A
   flexible model fits training data almost perfectly but is at chance on new students. Most
   label variance is between people. My interpretation is that these 14-day summaries carry
   limited information about new students, but I have not proven the cause.
5. **Why balanced accuracy and not accuracy?**
   Only about 18% of weeks are elevated. "Always no" gets 82% accuracy and finds nobody.
   Balanced accuracy gives 0.5 for that.
6. **Why logistic regression over the random forest or boosting?**
   It had the best grouped-CV balanced accuracy, and the more flexible models never beat it
   consistently. With weak signals, the simpler, regularized model is easier to defend and
   interpret.
7. **How were hyperparameters chosen?**
   Grid search over a small grid on participant-grouped folds of the training participants,
   by balanced accuracy. In the improvement round I used nested CV, so tuning never saw the
   folds used for scoring.
8. **Your Year 2 test was inspected twice. Is that a problem?**
   Yes, so those numbers are labelled exploratory. The pre-registered result is the frozen
   Year 4 evaluation, run once with hash-checked models.
9. **Is Year 4 a test on new people?**
   Not guaranteed. About 58% of Year 4 participants may have taken part earlier, and IDs cannot
   be linked. I call it cross-year performance with possible returning participants.
10. **What does the 95% interval mean?**
    It is the 2.5th-97.5th percentile of the metric over 1,000 resamples of participants. It
    shows how much the number could move with a different sample of students from this cohort.
    It does not cover model-selection uncertainty.
11. **Why exclude `_norm` features and two screen summaries?**
    `_norm` uses each person's whole-study statistics, which include future data. The two screen
    summaries do not add up from daily values, and we could not verify their window edge.
12. **What does the label actually measure?**
    The PHQ-4 depression items, with a cut-off of >= 3 that we inferred from the data. The
    weekly recall period is undocumented. The secondary label also includes anxiety items.
13. **Why is precision so low, and could you tune the threshold?**
    With 18% prevalence, weak signal and balanced class weights, many weeks get flagged. Tuning
    the threshold on Year 4 would be cheating. Tuning it on training folds is possible future
    work; we fixed 0.5 in advance.
14. **What did the improvement experiments show?**
    Time-based features changed balanced accuracy by about +0.001 to +0.004, and gradient
    boosting was worse or no better. Nothing passed our pre-set rule, so we kept the baseline.
15. **What did you personally verify, and what did the AI assistant do?**
    *(Answer honestly in your own words.)* Be ready to explain any function in this document
    and to run `pytest` and `./reproduce.sh`. Know which numbers come from which setting
    (`docs/final_results_reference.md`).

**Before presenting, verify yourself:** run `.venv/bin/python -m pytest -q tests`. Open
`reports/runs/cross_year/cross_year_results.csv` and find 0.5502. Read the `assert` lines in
`window_stats` and `split.assign`. Be able to explain why `class_weight="balanced"` and
`StratifiedGroupKFold` matter.
