"""Improved temporal features (configurations B and D of docs/improvement_plan.md).

Computed from VERIFIED DAILY values only (the same daily signals the baseline already uses,
`DAILY_SIGNALS` in build_dataset.py; their calendar-day attribution was checked in audit.py:
provided 14dhist values equal the sum/mean of these daily values over [t-13, t]).
Nothing here re-aggregates a provided rolling summary, fills a missing day with zero, or uses
`_norm`/`_dis` (whole-study) versions.

Window (identical to the baseline): cutoff c = survey_date - 1; window = [c-13, c] =
[survey-14, survey-1]. Halves: prior week = [c-13, c-7], recent week = [c-6, c].
Minimum data (else the feature is missing, then imputed inside training folds):
  * recent-minus-prior: >= 3 observed days in EACH 7-day half.
  * mean absolute day-to-day change: >= 3 pairs of consecutive observed days.
  * unlock-count spread: >= 4 observed days (same rule as the baseline spreads).
  * longest gap and coverage change: always defined.
The example-level coverage rule is unchanged (>= 7 of 14 days Fitbit AND phone).

Run (from src/):  ../.venv/bin/python temporal_features.py
Outputs (local, git-ignored): outputs/temporal_<year>.parquet
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from build_dataset import DAILY_SIGNALS, WINDOW_DAYS
from common import feature_path, load_config, read_csv_cols
from dev_common import DEV_YEARS, _guard, load_dev

HALF = 7
MIN_DAYS_PER_HALF = 3
MIN_PAIRS = 3

CANDIDATES = {
    "sleep_asleep_min_recent_minus_prior":
        "Mean nightly minutes asleep, recent week [c-6,c] minus prior week [c-13,c-7] (>=3 days in each)",
    "steps_recent_minus_prior":
        "Mean daily steps, recent week minus prior week (>=3 days in each)",
    "screen_min_recent_minus_prior":
        "Mean daily screen minutes, recent week minus prior week (>=3 days in each)",
    "sleep_asleep_min_mean_abs_change":
        "Mean |change| in minutes asleep between consecutive observed nights (>=3 pairs)",
    "steps_mean_abs_change":
        "Mean |change| in daily steps between consecutive observed days (>=3 pairs)",
    "fitbit_longest_gap_days":
        "Longest run of consecutive days with neither a sleep record nor a step count (0-14)",
    "phone_longest_gap_days":
        "Longest run of consecutive days without screen data (0-14)",
    "unlocks_daily_std":
        "Std. dev. of daily unlock counts (>=4 observed days)",
    "fitbit_coverage_recent_minus_prior":
        "Share of recent-week days with Fitbit data (sleep or steps) minus share in the prior week",
    "phone_coverage_recent_minus_prior":
        "Share of recent-week days with screen data minus share in the prior week",
}
# Screening rule (unsupervised, fixed before any comparison; docs/improvement_plan.md):
# drop a candidate whose |Spearman rho| with any baseline feature or earlier-kept candidate is
# >= 0.85 in either development year (it would mostly duplicate information already present).
# Applied in diagnose.py -> reports/runs/improvement/diagnostics/tables/candidate_screening.csv
REDUNDANCY_LIMIT = 0.85
NEW_FEATURES = {k: CANDIDATES[k] for k in [
    "sleep_asleep_min_recent_minus_prior", "steps_recent_minus_prior", "unlocks_daily_std",
    "fitbit_coverage_recent_minus_prior", "phone_coverage_recent_minus_prior"]}
SIGNALS = ["sleep_asleep_min", "steps", "screen_min"]
DAILY_USED = ["sleep_asleep_min", "steps", "screen_min", "unlocks"]


def load_daily(cfg, year: str) -> pd.DataFrame:
    _guard(year)
    parts = []
    for mod in ["sleep", "steps", "screen"]:
        cols = list(DAILY_SIGNALS[mod])
        f = read_csv_cols(feature_path(cfg, mod, year), ["pid", "date"] + cols)
        assert not f.duplicated(["pid", "date"]).any()
        parts.append(f.rename(columns=DAILY_SIGNALS[mod]).set_index(["pid", "date"]))
    daily = pd.concat(parts, axis=1)
    assert daily.index.is_unique
    return daily


def _recent_minus_prior(v: np.ndarray) -> float:
    prior, recent = v[:HALF], v[HALF:]
    if np.isfinite(prior).sum() < MIN_DAYS_PER_HALF or np.isfinite(recent).sum() < MIN_DAYS_PER_HALF:
        return np.nan
    return float(np.nanmean(recent) - np.nanmean(prior))


def _mean_abs_change(v: np.ndarray) -> float:
    d = np.abs(np.diff(v))          # NaN unless both consecutive days are observed
    d = d[np.isfinite(d)]
    return float(d.mean()) if len(d) >= MIN_PAIRS else np.nan


def _longest_gap(observed: np.ndarray) -> int:
    best = run = 0
    for o in observed:
        run = 0 if o else run + 1
        best = max(best, run)
    return best


def temporal_stats(daily: pd.DataFrame, ex: pd.DataFrame) -> pd.DataFrame:
    by_pid = {p: g.droplevel(0) for p, g in daily.groupby(level=0)}
    rows = []
    for r in ex.itertuples():
        days = pd.date_range(r.cutoff_date - pd.Timedelta(days=WINDOW_DAYS - 1), r.cutoff_date)
        g = by_pid.get(r.pid)
        w = (g.reindex(days) if g is not None else pd.DataFrame(index=days, columns=daily.columns)).astype(float)
        assert len(w) == WINDOW_DAYS and w.index.max() <= r.cutoff_date < r.survey_date, "future-data leak"
        rec = {"example_id": r.example_id}
        for s in SIGNALS:
            rec[f"{s}_recent_minus_prior"] = _recent_minus_prior(w[s].to_numpy())
        rec["sleep_asleep_min_mean_abs_change"] = _mean_abs_change(w["sleep_asleep_min"].to_numpy())
        rec["steps_mean_abs_change"] = _mean_abs_change(w["steps"].to_numpy())
        rec["fitbit_longest_gap_days"] = _longest_gap((w["sleep_asleep_min"].notna() | w["steps"].notna()).to_numpy())
        rec["phone_longest_gap_days"] = _longest_gap(w["screen_min"].notna().to_numpy())
        u = w["unlocks"]
        rec["unlocks_daily_std"] = u.std() if u.notna().sum() >= 4 else np.nan
        fit = (w["sleep_asleep_min"].notna() | w["steps"].notna()).to_numpy(float)
        ph = w["screen_min"].notna().to_numpy(float)
        rec["fitbit_coverage_recent_minus_prior"] = fit[HALF:].mean() - fit[:HALF].mean()
        rec["phone_coverage_recent_minus_prior"] = ph[HALF:].mean() - ph[:HALF].mean()
        # alignment check only (not a model input): our daily mean vs the provided 14dhist mean
        rec["_check_steps_mean"] = w["steps"].mean()
        rows.append(rec)
    return pd.DataFrame(rows)


def temporal_path(cfg, year):
    return cfg["outputs_dir"] / f"temporal_{year}.parquet"


def build_temporal(cfg, year: str) -> pd.DataFrame:
    ex = load_dev(cfg, year)          # development rows only (Year 2 test rows never loaded)
    t = temporal_stats(load_daily(cfg, year), ex)
    t.to_parquet(temporal_path(cfg, year), index=False)
    return t


def with_temporal(cfg, year: str) -> pd.DataFrame:
    """Development examples + new temporal columns (built if missing)."""
    d = load_dev(cfg, year)
    p = temporal_path(cfg, year)
    t = pd.read_parquet(p) if p.exists() else build_temporal(cfg, year)
    out = d.merge(t, on="example_id", how="left", validate="one_to_one")
    assert len(out) == len(d) and out["fitbit_longest_gap_days"].notna().all()
    assert set(CANDIDATES) <= set(out.columns), "temporal file is stale; rerun temporal_features.py"
    return out


def main():
    cfg = load_config(writes="temporal_features")
    for y in DEV_YEARS:
        t = build_temporal(cfg, y)
        print(y, t.shape, t[list(CANDIDATES)].isna().mean().round(3).to_dict())


if __name__ == "__main__":
    main()
