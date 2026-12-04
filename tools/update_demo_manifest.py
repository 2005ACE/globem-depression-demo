"""Write (or check) MANIFEST.json: SHA-256 of the files the hosted Streamlit demo runs from.

    .venv/bin/python tools/update_demo_manifest.py           # rewrite after changing a demo file
    .venv/bin/python tools/update_demo_manifest.py --check   # exit 1 if MANIFEST.json is stale

This is a deployment manifest only. The frozen model's own record (settings, threshold and the
hash of every frozen model) is reports/runs/cross_year/frozen_pipeline.json and is never edited.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO_FILES = [
    ".streamlit/config.toml", "app/demo_core.py", "app/streamlit_app.py",
    "src/build_dataset.py", "src/common.py", "src/preprocess.py",
    "outputs/frozen/y_dep_subscale__logistic_regression.joblib",
    "reports/runs/cross_year/frozen_pipeline.json", "reports/runs/cross_year/cross_year_results.csv",
    "synthetic/verification_cases.json", "verify_deploy.py", "requirements.txt",
]


def manifest() -> dict:
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in DEMO_FILES}


def main():
    path = ROOT / "MANIFEST.json"
    m = manifest()
    rec = json.loads((ROOT / "reports/runs/cross_year/frozen_pipeline.json").read_text())
    model = "outputs/frozen/y_dep_subscale__logistic_regression.joblib"
    if m[model] != rec["models"]["y_dep_subscale__logistic_regression"]["sha256"]:
        raise SystemExit("primary model hash differs from frozen_pipeline.json; not writing a manifest")
    if "--check" in sys.argv:
        old = json.loads(path.read_text())
        stale = sorted(k for k in set(m) | set(old) if m.get(k) != old.get(k))
        print("MANIFEST.json up to date" if not stale else f"MANIFEST.json stale for: {stale}")
        sys.exit(1 if stale else 0)
    path.write_text(json.dumps(m, indent=1) + "\n")
    print(f"wrote {path.name} ({len(m)} files)")


if __name__ == "__main__":
    main()
