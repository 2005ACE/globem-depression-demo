"""Location feature timing audit (Year 2, aggregate output only).

Run (from src/):  ../.venv/bin/python audit_location.py

Checks, for the cluster-independent Doryab features we consider using:
  1. missingness and exact-zero share of daily (allday) values,
  2. whether the provided 14dhist value equals a window aggregate of daily values
     (only possible for totaldistance, which is additive),
  3. whether allday equals the sum of the four day parts (segment consistency),
  4. whether _norm versions use whole-period participant statistics (as for other sensors).
Writes reports/tables/audit_location_*.csv and reports/audit_location.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from audit import window_agg
from common import feature_path, load_config, read_csv_cols, read_header, split_col

P = "f_loc:phone_locations_doryab_"
CANDIDATES = ["totaldistance", "loglocationvariance", "movingtostaticratio", "avgspeed", "varspeed"]
PARTS = ["morning", "afternoon", "evening", "night"]


def main():
    cfg = load_config(writes="audit_location")
    path = feature_path(cfg, "location")
    hdr = read_header(path)
    cat = pd.Series([f"{s[0]}:{s[1].split('_')[2]}" if s else None for s in map(split_col, hdr)]).value_counts()
    cols = ["pid", "date"] + [f"{P}{f}:{s}" for f in CANDIDATES for s in ["allday", "14dhist"] + PARTS] \
        + [f"{P}totaldistance_norm:allday"]
    df = read_csv_cols(path, cols)
    assert not df.duplicated(["pid", "date"]).any()

    rows = []
    for f in CANDIDATES:
        x = df[f"{P}{f}:allday"]
        rows.append({"feature": f, "allday_missing_share": round(x.isna().mean(), 4),
                     "allday_exact_zero_share_of_nonmissing": round((x == 0).sum() / x.notna().sum(), 4),
                     "n_inf": int(np.isinf(x).sum()),
                     "hist14_missing_share": round(df[f"{P}{f}:14dhist"].isna().mean(), 4)})
    miss = pd.DataFrame(rows)

    # 14dhist window check (additive feature only) + segment consistency + norm check
    win, seg, nrm_full, nrm_past = [], [], [], []
    for _, d in df.groupby("pid"):
        d = d.set_index("date").sort_index()
        d = d.reindex(pd.date_range(d.index.min(), d.index.max()))
        x, y = d[f"{P}totaldistance:allday"], d[f"{P}totaldistance:14dhist"]
        for name, (lo, hi) in {"[t-13, t]": (13, 0), "[t-14, t-1]": (14, 1)}.items():
            est = window_agg(x, lo, hi, "sum")
            ok = y.notna() & est.notna()
            win.append(pd.DataFrame({"window": name, "match": np.isclose(est[ok], y[ok], rtol=1e-4, atol=1e-3),
                                     "ratio": (y[ok] / est[ok].replace(0, np.nan)).to_numpy()}))
        parts = d[[f"{P}totaldistance:{p}" for p in PARTS]].sum(axis=1, min_count=1)
        ok = x.notna() & parts.notna()
        seg.append(np.isclose(x[ok], parts[ok], rtol=1e-4, atol=1e-3))
        n = d[f"{P}totaldistance_norm:allday"]
        q = x.quantile(.95) - x.quantile(.05)
        okn = x.notna() & n.notna()
        if q > 0 and okn.any():
            nrm_full.append(np.isclose(((x - x.median()) / q)[okn], n[okn], atol=1e-4))
            eq = x.expanding().quantile(.95) - x.expanding().quantile(.05)
            m = okn & (eq > 0)
            nrm_past.append(np.isclose(((x - x.expanding().median()) / eq)[m], n[m], atol=1e-4))
    w = pd.concat(win, ignore_index=True)
    wtab = w.groupby("window").agg(n=("match", "size"), match_rate=("match", "mean"),
                                   ratio_median=("ratio", "median"),
                                   ratio_p05=("ratio", lambda v: v.quantile(.05)),
                                   ratio_p95=("ratio", lambda v: v.quantile(.95))).round(4).reset_index()
    other = pd.DataFrame([
        {"check": "totaldistance allday == sum of 4 day parts", "rate": round(np.concatenate(seg).mean(), 4)},
        {"check": "totaldistance_norm == whole-period per-participant scaling", "rate": round(np.concatenate(nrm_full).mean(), 4)},
        {"check": "totaldistance_norm == past-only scaling", "rate": round(np.concatenate(nrm_past).mean(), 4)},
    ])
    T = cfg["reports_dir"] / "tables"
    miss.to_csv(T / "audit_location_missingness.csv", index=False)
    wtab.to_csv(T / "audit_location_totaldistance_window.csv", index=False)
    other.to_csv(T / "audit_location_other_checks.csv", index=False)
    print("location column groups (type:provider):", cat.to_dict())
    print(miss.to_string(index=False)); print(wtab.to_string(index=False)); print(other.to_string(index=False))
    return miss, wtab, other, cat


if __name__ == "__main__":
    main()
