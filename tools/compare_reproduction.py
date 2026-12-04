"""Compare a reproduction run (reproduction/) with the committed original record (reports/, outputs/).

    .venv/bin/python tools/compare_reproduction.py [reproduction_dir]

Prints and saves (reproduction/reports/reproduction_check.md) one line per file:
IDENTICAL, EQUAL (numbers equal within 1e-6, formatting may differ), DIFFERENT, or MISSING.
Participant-level files (examples, splits) are compared locally and only a yes/no is printed.
Timing columns (fit_seconds) and run metadata (code_commit, config path) are ignored.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IGNORE_COLS = {"fit_seconds"}
IGNORE_KEYS = {"code_commit"}


def _drop_keys(o):
    if isinstance(o, dict):
        return {k: _drop_keys(v) for k, v in o.items() if k not in IGNORE_KEYS}
    if isinstance(o, list):
        return [_drop_keys(v) for v in o]
    return o


def compare_csv(a: Path, b: Path) -> str:
    x, y = pd.read_csv(a), pd.read_csv(b)
    x, y = x.drop(columns=[c for c in IGNORE_COLS if c in x]), y.drop(columns=[c for c in IGNORE_COLS if c in y])
    if list(x.columns) != list(y.columns) or len(x) != len(y):
        return "DIFFERENT (shape/columns)"
    if x.equals(y):
        return "IDENTICAL"
    bad = []
    for c in x.columns:
        if pd.api.types.is_numeric_dtype(x[c]) and pd.api.types.is_numeric_dtype(y[c]):
            if not np.allclose(x[c].to_numpy(float), y[c].to_numpy(float), atol=1e-6, equal_nan=True):
                bad.append(c)
        elif not x[c].astype(str).equals(y[c].astype(str)):
            bad.append(c)
    return "EQUAL" if not bad else f"DIFFERENT ({', '.join(bad[:6])})"


def compare_json(a: Path, b: Path) -> str:
    x, y = _drop_keys(json.loads(a.read_text())), _drop_keys(json.loads(b.read_text()))
    return "IDENTICAL" if x == y else "DIFFERENT"


def main():
    repro = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reproduction"
    rows = []
    for f in sorted((ROOT / "reports").rglob("*")):
        if f.suffix not in (".csv", ".json", ".md") or f.name in ("results_summary.md", "improvement_presentation_summary.md"):
            continue
        rel = f.relative_to(ROOT / "reports")
        g = repro / "reports" / rel
        if not g.exists():
            rows.append((str(rel), "MISSING in reproduction")); continue
        if f.suffix == ".csv":
            rows.append((str(rel), compare_csv(f, g)))
        elif f.suffix == ".json":
            rows.append((str(rel), compare_json(f, g)))
        else:
            rows.append((str(rel), "IDENTICAL" if f.read_text() == g.read_text() else "DIFFERENT (text)"))
    # participant-level intermediates: compared locally, only yes/no reported
    for name in ["split_INS-W_2.json", "dev_folds_INS-W_3.json"]:
        a, b = ROOT / "outputs" / name, repro / "outputs" / name
        if a.exists() and b.exists():
            rows.append((f"outputs/{name} (local, IDs not shown)", compare_json(a, b)))
    for y in ["INS-W_2", "INS-W_3", "INS-W_4"]:
        a, b = ROOT / "outputs" / f"examples_{y}.parquet", repro / "outputs" / f"examples_{y}.parquet"
        if a.exists() and b.exists():
            same = pd.read_parquet(a).equals(pd.read_parquet(b))
            rows.append((f"outputs/examples_{y}.parquet (local)", "IDENTICAL" if same else "DIFFERENT"))
    t = pd.DataFrame(rows, columns=["file", "status"])
    counts = t.status.str.split(" ").str[0].value_counts().to_dict()
    md = ["# Reproduction check", "", f"Compared against the committed record. Summary: {counts}", "",
          "| File | Status |", "|---|---|"] + [f"| `{r.file}` | {r.status} |" for r in t.itertuples()]
    (repro / "reports").mkdir(parents=True, exist_ok=True)
    (repro / "reports" / "reproduction_check.md").write_text("\n".join(md) + "\n")
    print(t.to_string(index=False)); print(counts)


if __name__ == "__main__":
    main()
