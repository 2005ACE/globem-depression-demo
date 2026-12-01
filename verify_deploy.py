"""Check this package: model hash, and scores on the synthetic cases equal those of the
original local app. Exits 1 on any difference. Reads no dataset."""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "app"))
import demo_core as core  # noqa: E402

h = core.verify_hashes()
present = h[h["unchanged"].notna()]
assert len(present) == 1 and present["unchanged"].all(), h
pipe = core.load_frozen()
cases = json.loads((HERE / "synthetic" / "verification_cases.json").read_text())
bad = 0
for c in cases:
    X = core.features_from_history(pd.DataFrame(c["history"]), c["bouts"])
    p = core.score(pipe, X)
    if p != c["local_app_score"]:
        bad += 1
        print("DIFF", c["name"], p, c["local_app_score"])
print(f"{len(cases)} synthetic cases, {bad} differences; threshold {core.threshold()}; model hash OK")
sys.exit(1 if bad else 0)
