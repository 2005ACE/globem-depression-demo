# Reproducibility: what was actually tested

## Clean-environment test (2026-11-25)
* A **new virtual environment** was built from `requirements.txt` with Python 3.13.1
  (`python3.13 -m venv`, then `pip install -r requirements.txt`) on the same macOS laptop (Apple
  silicon, 8 GB RAM). It was not the project's `.venv`. The resolved versions of all pinned and
  transitive scientific packages matched the original environment (`requirements-lock.txt`).
* `./reproduce.sh` was run with that interpreter (`PY=<clean venv>/bin/python`) and exited with
  status 0. It ran:
  * the 15 tests, including the synthetic end-to-end smoke test;
  * the data audit and location audit;
  * the Year 2 example build and split;
  * train and evaluate for both feature sets x both labels;
  * the location CV comparison;
  * `cross_year_eval.py reproduce` (refit of the frozen specification + Year 4 re-score, inside `reproduction/` only);
  * temporal features, diagnostics, and both improvement comparisons.
* `tools/compare_reproduction.py` compared 92 aggregate report files plus 5 local
  participant-level files with the committed record:
  * **87 report files identical.** These include every metric table, the Year 4 results and
    bootstrap CIs, the frozen-pipeline record (model SHA-256 hashes identical), the data audit,
    the location comparison and both improvement comparisons.
  * **5 files differ only in metadata, not in any number.** In 4 JSON files
    (`v2_primary/.../selected_model_*.json`, `test_counts_*.json`), the `status` description was
    reworded after the original run. In `improvement/comparison/tables/configurations.json`, the
    new `"screening": "pre_split"` label was added when the corrected run was introduced.
  * **Local intermediates identical:** the Year 2 split, the Year 3 development folds, and the Year
    2, 3 and 4 example tables (compared locally; IDs not printed).

## Smoke test without restricted data
`tests/test_smoke_synthetic.py` generates synthetic data with the GLOBEM layout and runs:
* build -> split -> train -> evaluate;
* cross-year freeze -> evaluate;
* temporal features -> nested comparison.

It also checks three safeguards: a second Year 4 evaluation or freeze is refused; the original
record is write-protected; non-original configs cannot target `outputs/` or `reports/`. The
test passes in both the project environment and the clean one.

## Not tested / limitations
* Only macOS with Python 3.13.1. Linux, Windows and other Python versions were not tried.
  Floating-point or library differences could change results slightly, especially the model
  hashes.
* The clean environment was on the same machine, so the pip cache and the local data copy
  were shared. No second machine or second dataset download was used.
* Figures (PNG) and the notebook were not compared or re-executed by the reproduction check.
* The synthetic smoke test does not cover `audit.py`, `audit_location.py` or `diagnose.py`
  (they need real-data structure); those ran only in the real-data reproduction.
* `reproduce.sh` needs the credentialed GLOBEM data. Without it, only the tests run.
* Runtime was not timed precisely; the full run took on the order of 20-30 minutes on this laptop.

## Submission-repository packaging check (2026-12-03)
The research code was moved, unchanged, into this repository (all `src/` files and all 122
`reports/` files are byte-identical to the research copy that the clean-environment test above
used). No experiment was re-run for packaging. Checks run on the exact staged contents, copied to
a separate folder, in a new Python 3.13.1 virtual environment built from `requirements.txt`, with
an empty home directory (so the dataset path could not resolve):
* `pytest tests`: 48 passed (synthetic smoke test, guard tests, demo tests).
* `verify_deploy.py`: primary model SHA-256 equal to `frozen_pipeline.json`; 25 synthetic cases
  re-scored, maximum absolute difference 0.0 (tolerance 1e-12). A 1e-9 change to a stored score
  was detected; a 1e-16 change was accepted.
* All 15 `src/` modules import; the three configs resolve to `outputs/`+`reports/`,
  `reproduction/` and `development/`; original mode refuses to write.
* The Streamlit app started (`/_stcore/health` = ok) and the coverage-failure path was checked
  in a browser.
* `tools/audit_repository.py`: 0 flags in the staged tree and history.
Not re-run: `./reproduce.sh` with the GLOBEM data (the evidence is the 2026-11-25 test above).
