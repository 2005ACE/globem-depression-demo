"""Verify the demo against the frozen record. Reads no dataset. Exit code 1 on any failure.

    python verify_deploy.py

Checks
1. Model file: SHA-256 of outputs/frozen/y_dep_subscale__logistic_regression.joblib must EQUAL the
   hash in reports/runs/cross_year/frozen_pipeline.json (exact, byte-for-byte).
2. Predictions: each of the 25 synthetic cases in synthetic/verification_cases.json is re-scored and
   compared with the score the original local app produced (stored, never edited). Scores must be
   finite, within [0, 1], agree within an absolute tolerance of 1e-12 (rtol = 0), and give the same
   category at the frozen 0.5 threshold.

Why a tolerance: the same model on different platforms or BLAS builds can differ in the last bits
of a float (about 1e-16 was observed on Linux/Python 3.12). 1e-12 is about 10,000 times larger than
that rounding noise and about a billion times smaller than the smallest score change the app
displays (0.001), so it accepts rounding differences and rejects any real change in the model or
the feature code. This is numerical agreement, not byte-for-byte equality of the predictions.
"""
import json
import math
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "app"))
import demo_core as core  # noqa: E402

ATOL = 1e-12
failures = []

h = core.verify_hashes()
primary = h[h["model file"] == f"{core.MODEL_KEY}.joblib"].iloc[0]
if primary["unchanged"] is not True:
    failures.append(f"primary model hash differs: {primary['current sha256']} != {primary['recorded sha256']}")
present = h[h["unchanged"].notna()]
if not present["unchanged"].all():
    failures.append("a frozen model file present in outputs/frozen/ does not match its recorded hash")

thr = core.threshold()
pipe = core.load_frozen()
cases = json.loads((HERE / "synthetic" / "verification_cases.json").read_text())
max_diff = 0.0
for c in cases:
    X = core.features_from_history(pd.DataFrame(c["history"]), c["bouts"])
    p, ref = core.score(pipe, X), c["local_app_score"]
    if not (math.isfinite(p) and 0.0 <= p <= 1.0):
        failures.append(f"{c['name']}: score {p!r} is not a finite value in [0, 1]")
        continue
    diff = abs(p - ref)
    max_diff = max(max_diff, diff)
    if diff > ATOL:
        failures.append(f"{c['name']}: |{p!r} - {ref!r}| = {diff:.3e} > {ATOL:g}")
    if (p >= thr) != (ref >= thr):
        failures.append(f"{c['name']}: category differs at threshold {thr} ({p!r} vs {ref!r})")

print(f"model hash (exact): {'OK' if primary['unchanged'] is True else 'MISMATCH'}")
print(f"{len(cases)} synthetic cases re-scored; max |difference| = {max_diff:.3e} (tolerance {ATOL:g}, rtol 0); "
      f"threshold {thr}")
for f in failures:
    print("FAIL", f)
print("RESULT:", "PASS" if not failures else f"FAIL ({len(failures)} problem(s))")
sys.exit(1 if failures else 0)
