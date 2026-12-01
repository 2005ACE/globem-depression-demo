"""Steps 2-3 - Build one example per (participant, weekly PHQ-4 survey) with 14-day behavior features.

Run:  .venv/bin/python src/build_dataset.py

Timing (verified in audit.py):
  * A `:14dhist` value on date d summarizes calendar days [d-13, d] (d included).
  * Surveys only have a date, not a time, so behavior on the survey day may happen after
    the response. We therefore take features from the cutoff date c = survey_date - 1, i.e.
    the window [survey_date-14, survey_date-1]. No observation from the survey day or later
    is used.

Outputs (local only, git-ignored):  outputs/examples_<year>.parquet
Aggregate record:                    reports/tables/exclusions_<year>.csv, docs/feature_definitions.md
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import (PROJECT_ROOT, feature_path, load_config, read_csv_cols, read_small_csv,
                    save_json, year_dir)

WINDOW_DAYS = 14

# ---- Feature definitions -------------------------------------------------------------
# (a) Provided 14-day summaries, used as-is (raw version, never _norm/_dis). These are
#     per-episode or per-day averages, so they do not grow with the number of observed days.
HIST_FEATURES = {
    "sleep": {
        "f_slp:fitbit_sleep_summary_rapids_avgdurationasleepmain:14dhist":
            ("sleep_asleep_min_per_night", "Mean minutes asleep per main sleep episode"),
        "f_slp:fitbit_sleep_summary_rapids_avgdurationinbedmain:14dhist":
            ("sleep_inbed_min_per_night", "Mean minutes in bed per main sleep episode"),
        "f_slp:fitbit_sleep_summary_rapids_avgefficiencymain:14dhist":
            ("sleep_efficiency", "Mean Fitbit sleep efficiency score of main sleeps"),
        "f_slp:fitbit_sleep_summary_rapids_avgdurationtofallasleepmain:14dhist":
            ("sleep_latency_min", "Mean minutes to fall asleep per main sleep"),
        "f_slp:fitbit_sleep_summary_rapids_avgdurationawakemain:14dhist":
            ("sleep_awake_min_per_night", "Mean minutes awake during main sleep"),
    },
    "steps": {
        "f_steps:fitbit_steps_summary_rapids_avgsumsteps:14dhist":
            ("steps_daily_mean", "Mean daily step count over observed days"),
        "f_steps:fitbit_steps_summary_rapids_stdsumsteps:14dhist":
            ("steps_daily_std", "Std. dev. of daily step count (day-to-day variability)"),
        "f_steps:fitbit_steps_intraday_rapids_avgdurationsedentarybout:14dhist":
            ("sedentary_bout_mean_min", "Mean length (min) of sedentary bouts"),
        "f_steps:fitbit_steps_intraday_rapids_maxdurationsedentarybout:14dhist":
            ("sedentary_bout_max_min", "Longest sedentary bout (min)"),
        "f_steps:fitbit_steps_intraday_rapids_avgdurationactivebout:14dhist":
            ("active_bout_mean_min", "Mean length (min) of active bouts"),
    },
    "screen": {
        "f_screen:phone_screen_rapids_avgdurationunlock:14dhist":
            ("unlock_session_mean_min", "Mean length (min) of a phone-unlock session"),
        "f_screen:phone_screen_rapids_stddurationunlock:14dhist":
            ("unlock_session_std_min", "Std. dev. of unlock-session length (min)"),
    },
}

# (b) Daily (allday/night) values, aggregated by us over the same window [c-13, c].
#     Used only where the provided 14dhist value is a window *total* (it would scale with
#     how many days had data) or where 14dhist has no day-to-day spread/trend.
DAILY_SIGNALS = {
    "sleep": {"f_slp:fitbit_sleep_summary_rapids_sumdurationasleepmain:allday": "sleep_asleep_min"},
    "steps": {"f_steps:fitbit_steps_summary_rapids_maxsumsteps:allday": "steps"},
    "screen": {"f_screen:phone_screen_rapids_sumdurationunlock:allday": "screen_min",
               "f_screen:phone_screen_rapids_countepisodeunlock:allday": "unlocks",
               "f_screen:phone_screen_rapids_sumdurationunlock:night": "screen_night_min"},
    # Cluster-independent Doryab location features only (see docs/location_cv_plan.md).
    "location": {"f_loc:phone_locations_doryab_totaldistance:allday": "loc_distance_m",
                 "f_loc:phone_locations_doryab_loglocationvariance:allday": "loc_logvariance",
                 "f_loc:phone_locations_doryab_movingtostaticratio:allday": "loc_static_ratio"},
}
# Which daily signal defines "this modality was observed that day" (coverage).
COVERAGE_SIGNAL = {"sleep": "sleep_asleep_min", "steps": "steps", "screen": "screen_min",
                   "location": "loc_distance_m"}
# Statistics computed from daily signals (name -> description)
DERIVED = {
    "sleep_asleep_min_daily_std": "Std. dev. of nightly minutes asleep (>=4 observed days)",
    "sleep_asleep_min_trend": "OLS slope of nightly minutes asleep per day (>=4 observed days)",
    "steps_trend": "OLS slope of daily steps per day (>=4 observed days)",
    "screen_min_daily_mean": "Mean daily minutes of unlocked screen time",
    "screen_min_daily_std": "Std. dev. of daily screen minutes (>=4 observed days)",
    "screen_min_trend": "OLS slope of daily screen minutes per day (>=4 observed days)",
    "unlocks_daily_mean": "Mean number of unlock episodes per day",
    "screen_night_min_daily_mean": "Mean daily screen minutes between 12am and 6am",
    "coverage_sleep": "Fraction of the 14 days with a main-sleep record",
    "coverage_steps": "Fraction of the 14 days with a daily step count",
    "coverage_screen": "Fraction of the 14 days with screen data",
}
LOCATION_DERIVED = {
    "loc_distance_km_daily_mean": "Mean daily distance travelled (km), Doryab totaldistance",
    "loc_logvariance_daily_mean": "Mean daily log location variance (Doryab)",
    "loc_static_ratio_daily_mean": "Mean daily moving-to-static ratio (Doryab, RAPIDS definition)",
    "coverage_location": "Fraction of the 14 days with location data",
}
MIN_DAYS_FOR_SPREAD = 4


def ols_slope(y: np.ndarray) -> float:
    x = np.arange(len(y), dtype=float)
    m = ~np.isnan(y)
    if m.sum() < MIN_DAYS_FOR_SPREAD:
        return np.nan
    xm = x[m] - x[m].mean()
    return float((xm * (y[m] - y[m].mean())).sum() / (xm ** 2).sum())


def window_stats(daily: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily signals over [cutoff-13, cutoff] for every label row.

    `daily` is indexed by (pid, date) with one column per signal. Raises if any value with
    date > cutoff would be used (future-data guard).
    """
    out = []
    by_pid = {p: g.droplevel(0) for p, g in daily.groupby(level=0)}
    for row in labels.itertuples():
        start = row.cutoff_date - pd.Timedelta(days=WINDOW_DAYS - 1)
        days = pd.date_range(start, row.cutoff_date)
        g = by_pid.get(row.pid)
        w = (g.reindex(days) if g is not None else pd.DataFrame(index=days, columns=daily.columns))
        assert w.index.max() <= row.cutoff_date < row.survey_date, "future-data leak"
        w = w.astype(float)
        rec = {"example_id": row.example_id}
        for mod, sig in COVERAGE_SIGNAL.items():
            rec[f"coverage_{mod}"] = w[sig].notna().mean()
        enough = lambda s: s.notna().sum() >= MIN_DAYS_FOR_SPREAD
        for sig in ["sleep_asleep_min", "screen_min"]:
            rec[f"{sig}_daily_std"] = w[sig].std() if enough(w[sig]) else np.nan
        for sig in ["sleep_asleep_min", "steps", "screen_min"]:
            rec[f"{sig}_trend"] = ols_slope(w[sig].to_numpy())
        for sig in ["screen_min", "unlocks", "screen_night_min"]:
            rec[f"{sig}_daily_mean"] = w[sig].mean()
        rec["loc_distance_km_daily_mean"] = w["loc_distance_m"].mean() / 1000.0
        rec["loc_logvariance_daily_mean"] = w["loc_logvariance"].mean()
        rec["loc_static_ratio_daily_mean"] = w["loc_static_ratio"].mean()
        out.append(rec)
    return pd.DataFrame(out)


def load_labels(cfg: dict, year: str) -> tuple[pd.DataFrame, list[dict]]:
    d = read_small_csv(year_dir(cfg, year) / "SurveyData" / "dep_weekly.csv")
    d["date"] = pd.to_datetime(d["date"])
    log = [{"step": "dep_weekly.csv rows", "rows": len(d), "participants": d.pid.nunique()}]
    # Keep only weekly PHQ-4 EMA rows. Rows without a PHQ-4 total are end-of-term BDI-II
    # entries (different instrument and recall period) and are excluded.
    d = d[d["phq4"].notna()].copy()
    log.append({"step": "keep weekly PHQ-4 rows (drop end-term BDI-II rows)", "rows": len(d),
                "participants": d.pid.nunique()})
    to_bool = {True: 1, False: 0, "True": 1, "False": 0}
    d["y_dep_subscale"] = d["dep_weekly_subscale"].map(to_bool)
    d["y_phq4_total"] = d["dep"].map(to_bool)
    d = d[d["y_dep_subscale"].notna()].copy()  # never impute targets
    log.append({"step": "drop rows with missing depression-subscale label", "rows": len(d),
                "participants": d.pid.nunique()})
    # Protocol amendment 1 (docs/cross_year_protocol.md): more than one weekly PHQ-4 record
    # for the same participant and date is ambiguous -> drop all rows of that pair.
    # (Years 2-3 have none, so their examples are unchanged.)
    dup = d.duplicated(["pid", "date"], keep=False)
    if dup.any():
        d = d[~dup].copy()
        log.append({"step": "drop ambiguous duplicate (participant, date) PHQ-4 records", "rows": len(d),
                    "participants": d.pid.nunique()})
    assert not d.duplicated(["pid", "date"]).any(), "duplicate (pid, survey date) labels"
    d = d.rename(columns={"date": "survey_date"})
    d["cutoff_date"] = d["survey_date"] - pd.Timedelta(days=1)
    d["year"] = year
    d["example_id"] = np.arange(len(d))
    keep = ["example_id", "year", "pid", "survey_date", "cutoff_date", "y_dep_subscale", "y_phq4_total"]
    return d[keep].reset_index(drop=True), log


def build(cfg: dict, year: str) -> pd.DataFrame:
    labels, log = load_labels(cfg, year)

    # (a) provided 14-day summaries at the cutoff date
    X = labels[["example_id", "pid", "cutoff_date"]].copy()
    daily_parts = []
    for mod in cfg["modalities"]:
        hist_cols = list(HIST_FEATURES.get(mod, {}))
        daily_cols = list(DAILY_SIGNALS[mod])
        f = read_csv_cols(feature_path(cfg, mod, year), ["pid", "date"] + hist_cols + daily_cols)
        assert not f.duplicated(["pid", "date"]).any(), f"duplicate pid-date in {mod}"
        hist = f[["pid", "date"] + hist_cols].rename(
            columns={"date": "cutoff_date", **{c: HIST_FEATURES[mod][c][0] for c in hist_cols}})
        n_before = len(X)
        X = X.merge(hist, on=["pid", "cutoff_date"], how="left", validate="one_to_one")
        assert len(X) == n_before, "merge changed number of examples"
        daily_parts.append(f[["pid", "date"] + daily_cols]
                           .rename(columns=DAILY_SIGNALS[mod]).set_index(["pid", "date"]))
    daily = pd.concat(daily_parts, axis=1)
    assert daily.index.is_unique

    # (b) our window statistics from daily values (same window)
    W = window_stats(daily, labels)
    X = X.merge(W, on="example_id", how="left", validate="one_to_one")
    df = labels.merge(X.drop(columns=["pid", "cutoff_date"]), on="example_id", validate="one_to_one")
    df = df.replace([np.inf, -np.inf], np.nan)

    # Minimum coverage rule (decided before any model was fit; see docs/methods.md):
    # keep an example only if at least 7 of the 14 days have data in BOTH the Fitbit
    # (sleep or steps) and the phone (screen) sources.
    min_cov = cfg["min_feature_coverage"]
    fitbit_ok = df[["coverage_sleep", "coverage_steps"]].max(axis=1) >= min_cov
    phone_ok = df["coverage_screen"] >= min_cov
    log.append({"step": "has any feature data in window",
                "rows": int((df[["coverage_sleep", "coverage_steps", "coverage_screen"]].max(axis=1) > 0).sum()),
                "participants": df.loc[df[["coverage_sleep", "coverage_steps", "coverage_screen"]].max(axis=1) > 0, "pid"].nunique()})
    df = df[fitbit_ok & phone_ok].reset_index(drop=True)
    log.append({"step": f"coverage rule: >= {min_cov:.0%} of days for Fitbit AND phone", "rows": len(df),
                "participants": df.pid.nunique()})
    return df, log


def write_feature_doc(cols: list[str], target=None) -> None:
    lines = ["# Feature definitions", "",
             "Window: the 14 calendar days ending the day *before* the survey date "
             "([survey-14, survey-1]). Raw values only; GLOBEM `_norm`/`_dis` versions are not "
             "used because they are computed from each participant's whole study period.", "",
             "Units: durations in minutes, steps in steps, efficiency is Fitbit's score.", "",
             "| Model input | Source | Definition | Feature sets |", "|---|---|---|---|"]
    sets_of = lambda n: ", ".join(k for k, v in FEATURE_SETS.items() if n in v["features"])
    for mod, feats in HIST_FEATURES.items():
        for src, (name, desc) in feats.items():
            note = " (screen timing unverified)" if name in UNVERIFIED_TIMING else ""
            lines.append(f"| `{name}` | `{src}` (provided, at cutoff date) | {desc} | {sets_of(name)}{note} |")
    for name, desc in {**DERIVED, **LOCATION_DERIVED}.items():
        lines.append(f"| `{name}` | daily allday/night values (computed here) | {desc} | {sets_of(name)} |")
    lines += ["", "Missing-data fraction = 1 - coverage, so it is not added separately (it would be "
              "perfectly redundant). Missing sensor values are never filled with zero; they are "
              "imputed inside each training fold (median) with missingness indicators.", "",
              "Feature-set sizes: " + ", ".join(f"`{k}` {len(v['features'])}" for k, v in FEATURE_SETS.items())
              + ". v2 and later sets keep all daily screen features and exclude only the two screen 14dhist "
              "session-length summaries, because their "
              "window-edge timing cannot be verified (docs/methods.md). Location inputs and their timing "
              "checks: docs/location_cv_plan.md."]
    target = target or PROJECT_ROOT / "docs" / "feature_definitions.md"
    target.write_text("\n".join(lines) + "\n")


BASE_FEATURES = ([n for m in HIST_FEATURES.values() for n, _ in m.values()] + list(DERIVED))  # baseline 23
LOCATION_FEATURES = list(LOCATION_DERIVED)
FEATURE_COLUMNS = BASE_FEATURES + LOCATION_FEATURES

# Named feature sets. The examples file always contains every column; each run picks a set.
# Screen 14dhist summaries are computed from raw phone sessions across the window, so
# sessions crossing midnight are not split at day boundaries (audit: screen_14dhist_check).
# Whether a session that starts on the cutoff day and runs into the survey day is counted
# cannot be verified from the released features, so they are excluded from the primary set.
UNVERIFIED_TIMING = ["unlock_session_mean_min", "unlock_session_std_min"]
V2 = [c for c in BASE_FEATURES if c not in UNVERIFIED_TIMING]
SLEEP_ACTIVITY = ([n for n, _ in HIST_FEATURES["sleep"].values()] + [n for n, _ in HIST_FEATURES["steps"].values()]
                  + ["sleep_asleep_min_daily_std", "sleep_asleep_min_trend", "steps_trend",
                     "coverage_sleep", "coverage_steps"])
_LOC_CV = ("CV-ONLY variant (location comparison on training participants; see "
           "docs/location_cv_plan.md). Never evaluated on the Year 2 test set.")
FEATURE_SETS = {
    "v1_all_features": {
        "features": BASE_FEATURES,
        "status": "EXPLORATORY - first analysis; its test results were inspected before the "
                  "screen-summary timing issue was found. Kept for transparency, superseded by v2.",
    },
    "v2_primary": {
        "features": V2,
        "status": "PRIMARY feature set of baseline bb76268: sleep, steps and daily screen features; "
                  "excludes only the two unverified screen 14dhist summaries (model selection by CV on training "
                  "participants). Its test-set results are EXPLORATORY because the same test "
                  "participants had already been inspected in v1.",
    },
    "A_sleep_activity": {"features": SLEEP_ACTIVITY, "status": _LOC_CV},
    "B_sleep_activity_location": {"features": SLEEP_ACTIVITY + LOCATION_FEATURES, "status": _LOC_CV},
    "C_v2_primary": {"features": V2, "status": _LOC_CV},
    "D_v2_primary_location": {"features": V2 + LOCATION_FEATURES, "status": _LOC_CV},
}
CV_ONLY_SETS = ["A_sleep_activity", "B_sleep_activity_location", "C_v2_primary", "D_v2_primary_location"]


def features_for(feature_set: str) -> list[str]:
    return list(FEATURE_SETS[feature_set]["features"])


ID_COLUMNS = ["example_id", "year", "pid", "survey_date", "cutoff_date"]
TARGETS = ["y_dep_subscale", "y_phq4_total"]


def main():
    cfg = load_config(writes="build_dataset")
    year = cfg["year"]
    df, log = build(cfg, year)
    assert set(df.columns) == set(ID_COLUMNS + TARGETS + FEATURE_COLUMNS), "unexpected columns"
    df.to_parquet(cfg["outputs_dir"] / f"examples_{year}.parquet", index=False)
    pd.DataFrame(log).to_csv(cfg["reports_dir"] / "tables" / f"exclusions_{year}.csv", index=False)
    # docs/ is only rewritten in original mode; other modes write a copy next to their reports
    write_feature_doc(FEATURE_COLUMNS, None if cfg["mode"] == "original" else cfg["reports_dir"] / "feature_definitions.md")
    summary = {
        "year": year, "examples": len(df), "participants": int(df.pid.nunique()),
        "examples_per_participant_median": float(df.groupby("pid").size().median()),
        "prevalence_dep_subscale": round(df.y_dep_subscale.mean(), 4),
        "prevalence_phq4_total": round(df.y_phq4_total.mean(), 4),
        "participants_ever_positive_subscale": int(df.groupby("pid").y_dep_subscale.max().sum()),
        "feature_missing_share": df[FEATURE_COLUMNS].isna().mean().round(3).to_dict(),
    }
    save_json(summary, cfg["reports_dir"] / "tables" / f"dataset_summary_{year}.json")
    print(pd.DataFrame(log).to_string(index=False))
    print({k: v for k, v in summary.items() if k != "feature_missing_share"})


if __name__ == "__main__":
    main()
