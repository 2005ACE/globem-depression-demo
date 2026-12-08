# Estimating elevated depressive symptoms from phone and Fitbit behavior (GLOBEM)

Undergraduate machine-learning course project.

**Objective.** Estimate, for each weekly survey a university student answered, whether the
answer shows **elevated depressive symptoms**, using only sleep, step and phone-screen
behavior from the **14 days before** the survey.

**Prediction target.** One example = one eligible participant-week. Primary label
`y_dep_subscale`: GLOBEM's `dep_weekly_subscale` flag for the two depression items of the weekly
PHQ-4 (elevated = 1). The cut-off (sub-score ≥ 3) is **inferred from the released data, not
documented** by the dataset authors. Secondary label `y_phq4_total`: GLOBEM's `dep`
(PHQ-4 total > 2, documented; mixes anxiety and depression items).

This is research classification of self-reported survey answers. It is **not** a diagnostic or
screening tool, and the scores are not clinical probabilities.

* Every reported number and its source file: [`docs/final_results_reference.md`](docs/final_results_reference.md)
* Code walkthrough: [`docs/code_walkthrough.md`](docs/code_walkthrough.md)
* Final essay figures: [`reports/essay_figures/`](reports/essay_figures/)
* Optional educational demo (synthetic inputs only): <https://globem-depression-demo.streamlit.app>

## Contents
1. [Results](#results)
2. [Repository structure](#repository-structure)
3. [Environment and installation](#environment-and-installation)
4. [Quickstart without GLOBEM data](#quickstart-without-globem-data)
5. [Streamlit demo (optional)](#streamlit-demo-optional)
6. [Getting the GLOBEM data (authorized users only)](#getting-the-globem-data-authorized-users-only)
7. [Running the research pipeline](#running-the-research-pipeline)
8. [Method summary](#method-summary)
9. [Limitations](#limitations)
10. [Troubleshooting](#troubleshooting)
11. [Data handling](#data-handling)
12. [Attribution](#attribution)
13. [AI Assistance](#ai-assistance)

## Results
The numbers come from **different evaluation settings, which are not directly comparable**. All
of them are in `reports/` and explained in `docs/final_results_reference.md`.

| Setting | What it is | Primary-label result (balanced accuracy) |
|---|---|---|
| S1. Year 2 grouped CV | model selection on 168 Year 2 training participants, 5 participant-grouped folds | logistic regression **0.547 ± 0.031** (SD over folds); random forest 0.517 ± 0.004 |
| S2. Year 2 held-out test | 43 held-out participants; **exploratory**, because the same participants were inspected more than once | logistic regression 0.537 [95% CI 0.428, 0.649] |
| S3. Location comparison | CV only; adding location features | no improvement (0.539 vs. 0.547) |
| S5. Improvement round | **nested** participant-grouped CV, Year 2 and Year 3 separately; time-based features and gradient boosting; redundancy screen fitted inside every training fold (corrected run) | no configuration met the pre-set rule; the baseline logistic regression was kept (Y2 0.539, Y3 0.516) |
| **S4. Frozen cross-year evaluation** | trained on all eligible Year 2 + Year 3 surveys, applied **once** to Year 4 (1,616 surveys, 190 participants, 18.1% elevated) | **0.550 [0.508, 0.597]**; precision 0.231 [0.170, 0.298], recall 0.382 [0.294, 0.471]; TN/FP/FN/TP = 950/373/181/112. Dummy baseline: 0.500 (flags nothing) |

Intervals are 95% participant-level bootstrap intervals (1,000 resamples). The frozen model is a
small but measurable improvement over chance, with low precision. About 58% of Year 4 participants
may also have taken part in Year 2 or 3 and cannot be identified, so S4 is cross-year
performance with possible returning participants, not performance on entirely new people.

## Repository structure
```
src/                   research pipeline (one script per step; table below)
app/                   optional Streamlit demo: streamlit_app.py (UI) + demo_core.py (testable logic)
tests/                 unit tests, synthetic end-to-end smoke test, demo tests (no GLOBEM data needed)
tools/                 audit_repository.py (pre-publication check), compare_reproduction.py,
                       make_report_figures.py (figures from saved results)
docs/                  methods, feature definitions, protocols and plans, results, reproducibility
reports/               aggregate results only: tables, figures, plain-English summaries
  runs/cross_year/     frozen_pipeline.json (settings + SHA-256 of each frozen model) and Year 4 results
  figures_final/       presentation/report figures built from saved results
notebooks/             aggregate exploration notebook (reads reports/ only) and its generator
outputs/frozen/        y_dep_subscale__logistic_regression.joblib: the primary frozen model (the
                       only fitted model in the repository; publication permitted; hash-checked)
synthetic/             synthetic verification cases for the demo (no participant data)
config.yaml            ORIGINAL configuration (the committed record; write-protected)
config.reproduce.yaml  reproduction run  -> reproduction/   (git-ignored)
config.develop.yaml    new experiments   -> development/    (git-ignored)
reproduce.sh           re-runs every documented experiment into reproduction/ and compares
verify_deploy.py       demo check: model hash + 25 synthetic predictions
requirements.txt       pipeline + tests + demo; requirements-notebook.txt adds Jupyter;
                       requirements-lock.txt = full environment of the original runs
MANIFEST.json          SHA-256 of the demo's runtime files (deployment manifest; the frozen model's
                       own record is reports/runs/cross_year/frozen_pipeline.json)
```

| Step | Script (`src/`) | What it does |
|---|---|---|
| Data audit | `audit.py`, `audit_location.py` | schema, labels, window timing, `_norm` leakage, duplicates, missingness |
| Examples + features | `build_dataset.py` | label filtering, [survey−14, survey−1] window, features, coverage rule |
| Split | `split.py` | 20% of Year 2 participants held out; 5 participant-grouped CV folds (persisted) |
| Preprocessing | `preprocess.py` | fold-fitted filtering, median imputation + indicators, scaling, correlation screen |
| Training | `train.py` | dummy, logistic regression, random forest; `GridSearchCV` on grouped folds |
| Evaluation | `evaluate.py` | Year 2 held-out test (exploratory), participant bootstrap CIs, figures |
| Location comparison | `cv_compare.py` | CV only, training participants |
| Cross-year | `cross_year_eval.py` | `freeze` (fit Years 2–3) / `evaluate` Year 4 **once** / `reproduce` (check only) |
| Improvement round | `dev_common.py`, `temporal_features.py`, `diagnose.py`, `improve_models.py`, `improve_compare.py` | diagnostics; nested grouped CV of 4 configurations |

## Environment and installation
**Tested:** macOS (Apple silicon) with Python 3.13.1 and the versions pinned in
`requirements.txt` (full pipeline, tests and demo). The hosted demo runs on Streamlit Community
Cloud with Python 3.13 on Linux (demo only). Other operating systems and Python versions were not
tested; the pinned scikit-learn 1.5.2 is required to load the frozen model.

```bash
git clone https://github.com/2005ACE/globem-depression-demo.git
cd globem-depression-demo
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
```
(Windows: use `.venv\Scripts\python` instead of `.venv/bin/python`; not tested.)

## Quickstart without GLOBEM data
These steps need no dataset access.
```bash
.venv/bin/python -m pytest -q tests        # about 1-2 minutes
.venv/bin/python verify_deploy.py          # frozen model hash + 25 synthetic predictions
```
* `tests/test_smoke_synthetic.py` generates a small **synthetic** dataset with GLOBEM's folder
  layout and column names (`tests/synthetic_globem.py`) and runs build → split → train →
  evaluate → cross-year freeze/evaluate → temporal features → nested comparison in a temporary
  folder. It checks that the code runs end to end; its scores are meaningless.
* `tests/test_pipeline_checks.py` checks the guards on small synthetic tables: the window excludes
  the survey day, missing days are not zero-filled, trends need enough days, sparse/constant
  filtering and the correlation screen are fitted on training rows only, and split overlap is detected.
* The smoke tests also check that the original record is write-protected and that the one-time
  steps refuse a second run.
* `tests/test_demo_app.py` checks that the demo loads the frozen model, that its scores equal
  the frozen pipeline's `predict_proba` on identical synthetic inputs, and that the manual
  coefficient × value arithmetic reproduces the model output.
* To create the synthetic dataset on its own: `.venv/bin/python tests/synthetic_globem.py /tmp/synthetic_globem`

## Streamlit demo (optional)
An educational interface to the frozen primary model. *Educational research demo—not a
diagnosis or a tool for making health decisions.*
```bash
.venv/bin/streamlit run app/streamlit_app.py --server.address localhost
```
Then open <http://localhost:8501>. Hosted copy: <https://globem-depression-demo.streamlit.app>.

* Tab ① edits a **synthetic** 14-day history. Of the 21 model inputs, **11** are computed with the
  project's own feature code (`build_dataset.window_stats`), **7** are synthetic stand-ins for
  summaries GLOBEM provides ready-made, and **3** activity-bout summaries are entered directly.
* Tab ② shows the fitted preprocessing and logistic regression and traces one input row to its score.
* Tab ③ shows the saved aggregate Year 4 results (no participant data).
* The app loads `outputs/frozen/y_dep_subscale__logistic_regression.joblib` only if its SHA-256
  equals the hash in `reports/runs/cross_year/frozen_pipeline.json`. It never retrains anything
  and never writes files.

## Getting the GLOBEM data (authorized users only)
GLOBEM is a credentialed PhysioNet dataset: <https://physionet.org/content/globem/1.1/>. To use
it you need your own PhysioNet account, credentialing, the required training and a signed data
use agreement; then download it yourself. This repository does **not** contain the data. Read
`LICENSE.txt` in the download (PhysioNet Credentialed Health Data License 1.5.0). Keep the data
local; do not upload it, commit it, or paste participant records into online tools.

Expected layout (the folder that contains the four study years):
```
globem-dataset-multi-year-datasets-for-longitudinal-human-behavior-modeling-generalization-1.1/
  INS-W_1/ ... INS-W_4/
    FeatureData/        sleep.csv, steps.csv, screen.csv, location.csv, ...
    SurveyData/         dep_weekly.csv, ...
    ParticipantsInfoData/
```
Point the code to it with either `data_root:` in the config file or
`export GLOBEM_DATA_ROOT=/path/to/that/folder` (overrides the config). Year 1 is not used for
modeling (its weekly labels were generated by a model, not answered by participants).

## Running the research pipeline
These commands need the GLOBEM data. There are three modes; the config file sets the mode and
`GLOBEM_CONFIG` selects the config file.

| Mode | Config | Writes to | Purpose |
|---|---|---|---|
| original | `config.yaml` (default) | `outputs/`, `reports/` | the committed record. Scripts that write results **refuse to run** while it exists (deliberate override: `GLOBEM_ALLOW_OVERWRITE=1`) |
| reproduce | `config.reproduce.yaml` | `reproduction/` | re-run the documented experiments and compare with the record |
| develop | `config.develop.yaml` | `development/` | any **new** experiment |

A non-original config cannot point at `outputs/` or `reports/`. The Year 2 split is created
once and reused. `cross_year_eval.py freeze` refuses to refit an existing frozen pipeline;
`evaluate --confirm-protocol` refuses a second Year 4 evaluation and checks the frozen models'
SHA-256.

### Reproduce everything (about 15-25 minutes on an 8 GB laptop)
```bash
./reproduce.sh                     # refuses if reproduction/ exists; REPRO_FORCE=1 replaces it
```
It runs the tests, then every step below with `GLOBEM_CONFIG=config.reproduce.yaml`, and
finally `tools/compare_reproduction.py`, which writes `reproduction/reports/reproduction_check.md`
comparing every aggregate table with `reports/`. Earlier result (documented in
`docs/reproducibility.md`, from a clean environment): every reported number was reproduced; the
only differences were run metadata.

### Individual steps
```bash
export GLOBEM_CONFIG=$PWD/config.reproduce.yaml
cd src
../.venv/bin/python -W ignore audit.py                     # data audit tables
../.venv/bin/python -W ignore audit_location.py
../.venv/bin/python -W ignore build_dataset.py             # examples + features (Year 2)
../.venv/bin/python -W ignore split.py                     # participant split + CV folds
../.venv/bin/python -W ignore train.py    --target y_dep_subscale --feature-set v2_primary
../.venv/bin/python -W ignore evaluate.py --target y_dep_subscale --feature-set v2_primary
#   (also: --target y_phq4_total, --feature-set v1_all_features)
../.venv/bin/python -W ignore cv_compare.py                # location comparison (CV only)
../.venv/bin/python -W ignore cross_year_eval.py reproduce # refit frozen spec, re-score Year 4, compare
../.venv/bin/python -W ignore temporal_features.py
../.venv/bin/python -W ignore diagnose.py
../.venv/bin/python -W ignore improve_compare.py --screening in_fold    # corrected run
../.venv/bin/python -W ignore improve_compare.py --screening pre_split  # original (superseded) run
```

| Command | Main outputs (under `reproduction/`, or `outputs/` + `reports/` in original mode) |
|---|---|
| `audit.py`, `audit_location.py` | `reports/tables/audit_*.csv`, `audit_platform.json`, `reports/data_audit.md` |
| `build_dataset.py` | `outputs/examples_INS-W_2.parquet` (participant-level, never committed); `reports/tables/exclusions_INS-W_2.csv`, `dataset_summary_INS-W_2.json` |
| `split.py` | `outputs/split_INS-W_2.json` (contains participant IDs, never committed); `reports/tables/split_summary_INS-W_2.csv` |
| `train.py` | `outputs/models/<feature_set>/*.joblib`; `reports/runs/<feature_set>/tables/cv_best_*.csv`, `cv_grid_*.csv`, `selected_model_*.json` |
| `evaluate.py` | `reports/runs/<feature_set>/tables/model_comparison_*.csv`, `figures/` |
| `cv_compare.py` | `reports/runs/location_cv/` |
| `cross_year_eval.py reproduce` | refit frozen models and Year 4 scores in `reproduction/` + `reproduction_check.json` |
| `temporal_features.py`, `diagnose.py`, `improve_compare.py` | `outputs/temporal_*.parquet`; `reports/runs/improvement/...` |
| `tools/compare_reproduction.py` | `reproduction/reports/reproduction_check.md` |

The figures in `reports/figures_final/` are rebuilt from saved tables with
`.venv/bin/python tools/make_report_figures.py`. New experiments: use
`GLOBEM_CONFIG=config.develop.yaml`, select models only on the development folds
(`src/dev_common.py`), and never use Year 4 or the Year 2 held-out participants for choices.

## Method summary
* **Labels.** Weekly PHQ-4 rows only; end-of-term BDI-II rows (a different questionnaire) are
  dropped; rows with a missing label are dropped, never imputed; a (participant, date) pair with
  more than one weekly record is dropped entirely (protocol amendment 1; affects 2 Year 4 rows).
* **Window.** Cutoff = survey date − 1 day; window = [survey − 14, survey − 1]. The survey day is
  excluded because surveys have a date but no time. GLOBEM's 14-day summaries are read at the
  cutoff date; the project's own statistics use the same 14 calendar days (missing days stay
  missing). Raw features only; `_norm` and `_dis` versions are excluded because they are
  normalized over each person's whole study period.
* **Features (v2, 21).** 10 provided summaries (5 sleep, 2 steps, 3 activity bouts) and 11 computed
  ones (sleep SD and trend, steps trend, 5 daily screen features, 3 coverage fractions). Spread
  and trend need ≥ 4 observed days. Only the two screen session-length summaries whose timing at
  the window edge could not be verified are excluded. Definitions: `docs/feature_definitions.md`.
* **Coverage rule.** Keep a survey only if its preceding 14-day window
  contains at least 7 recorded sleep days OR at least 7 recorded step
  days, AND at least 7 recorded screen days. Sleep and step days are
  not combined to reach the seven-day requirement.
* **Preprocessing (inside scikit-learn pipelines, fitted on training folds only).** ±inf →
  missing; drop columns > 50% missing or constant; median imputation with missing-value
  indicators; standard scaling for logistic regression (not for tree models).
* **Models.** Dummy (prior), logistic regression (L2), random forest; gradient boosting in the
  improvement round. Tuning by `GridSearchCV` on participant-grouped folds, scored by balanced
  accuracy. Frozen primary model: logistic regression, C = 0.01, L2, `class_weight="balanced"`,
  threshold 0.5, fitted on all eligible Year 2 + Year 3 surveys (1,688 from 211 Year 2 participants
  and 877 from 133 Year 3 participants).
* **Uncertainty.** Participant bootstrap (1,000 resamples, seed 42) on fixed predictions.

Details and the reasoning for each choice: `docs/methods.md`, `docs/cross_year_protocol.md`,
`docs/improvement_plan.md`, `docs/improvement_results.md`.

## Limitations
* Labels are self-reported; the sub-scale cut-off is inferred; the weekly survey's recall period
  is not documented, so the 14-day window is not claimed to match it.
* Effects are small and precision is low (most flagged weeks are false alarms).
* The Year 2 test results are exploratory; the Year 4 cohort may include returning participants.
* One university; Years 3–4 were collected during the COVID-19 pandemic.
* The coverage rule removed 17–28% of examples with data, so results may favor consistent
  device users.
* Each participant contributes several overlapping windows; splits and the bootstrap are
  therefore participant-level.

## Troubleshooting
| Problem | Cause and fix |
|---|---|
| `FileNotFoundError ... GLOBEM` / `INS-W_2` not found | The dataset is not available or the path is wrong. Set `GLOBEM_DATA_ROOT` (section 6). The quickstart and demo do not need it. |
| `refusing to write into the original results` | Expected in original mode. Use `GLOBEM_CONFIG=config.reproduce.yaml` (or `config.develop.yaml`). |
| `reproduction/ exists` | Delete it or run `REPRO_FORCE=1 ./reproduce.sh`. |
| Demo: `...joblib not found` | Restore the committed model: `git checkout -- outputs/frozen`. |
| Demo: `SHA-256 differs ... refusing to load` | The model file was modified. Restore it with `git checkout -- outputs/frozen`; never re-save it. |
| Unpickling errors or warnings about scikit-learn versions | Install the pinned versions in a fresh environment (`requirements.txt`, Python 3.13); the model was saved with scikit-learn 1.5.2. |
| Import errors when running a `src/` script | Run the scripts from inside `src/` as shown above (they import each other by module name). |
| `verify_deploy.py` reports a difference | Check that the pinned versions are installed. Differences up to 1e-12 are accepted as floating-point rounding; anything larger indicates a changed model or feature code. |

## Data handling
* No raw data, participant-level examples, split assignments, per-participant predictions or
  participant IDs are in this repository. `outputs/` (except the one permitted model file),
  `reproduction/` and `development/` are git-ignored, as are all CSV files except the aggregate
  tables under `reports/`.
* `tools/audit_repository.py` scans the staged files **and all Git history** for participant IDs,
  ID-shaped tokens, identifier columns, data/model files, credentials, e-mail addresses and home
  paths, and prints counts only. Run it after staging and before every push.

## Attribution
* **Dataset:** Xu, X., Zhang, H., Sefidgar, Y., et al. (2023). *GLOBEM Dataset: Multi-Year
  Datasets for Longitudinal Human Behavior Modeling Generalization* (version 1.1). PhysioNet.
  <https://doi.org/10.13026/r9s1-s711>
* **Paper:** Xu, X., et al. (2022). GLOBEM Dataset: Multi-Year Datasets for Longitudinal Human
  Behavior Modeling Generalization. NeurIPS 2022 Datasets and Benchmarks Track.
  <https://arxiv.org/abs/2211.02733>
* **PhysioNet:** Pollard, T., et al. (2026). PhysioNet as a global platform for biomedical
  research. *Nature Health* 1(8), 792–795. <https://doi.org/10.1038/s44360-026-00096-z>
* The provided features were computed by the dataset authors with RAPIDS (Vega et al., 2021,
  *Frontiers in Digital Health*, <https://doi.org/10.3389/fdgth.2021.769823>); this project uses
  them and does not reimplement RAPIDS.
* **Software:** scikit-learn (Pedregosa et al., 2011, JMLR 12), pandas, NumPy, SciPy, matplotlib,
  PyArrow, joblib, PyYAML, pytest, Streamlit, Altair, Jupyter. No code was copied from other projects.
* **License:** no license has been chosen for this code.

## AI Assistance
Portions of the code and documentation were generated or revised using Claude.
