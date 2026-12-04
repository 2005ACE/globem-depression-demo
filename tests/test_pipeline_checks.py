"""Synthetic-data tests for the leakage/merge guards (no real participant data needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from build_dataset import WINDOW_DAYS, ols_slope, window_stats  # noqa: E402
from preprocess import DropSparseOrConstant  # noqa: E402
from split import assign  # noqa: E402


def _daily(pid="p1", start="2019-04-01", n=30):
    dates = pd.date_range(start, periods=n)
    vals = np.arange(n, dtype=float)  # value == day index, so window contents are traceable
    df = pd.DataFrame({"pid": pid, "date": dates, "sleep_asleep_min": vals, "steps": vals,
                       "screen_min": vals, "unlocks": vals, "screen_night_min": vals,
                       "loc_distance_m": vals * 1000, "loc_logvariance": vals, "loc_static_ratio": vals})
    return df.set_index(["pid", "date"])


def test_window_excludes_survey_day_and_future():
    daily = _daily()
    survey = pd.Timestamp("2019-04-21")  # day index 20
    labels = pd.DataFrame({"example_id": [0], "pid": ["p1"], "survey_date": [survey],
                           "cutoff_date": [survey - pd.Timedelta(days=1)]})
    out = window_stats(daily, labels).iloc[0]
    # window = days 6..19 -> mean 12.5; survey day (20) and later are not used
    assert out["screen_min_daily_mean"] == pytest.approx(np.mean(np.arange(6, 20)))
    assert out["coverage_screen"] == 1.0
    assert out["loc_distance_km_daily_mean"] == pytest.approx(np.mean(np.arange(6, 20)))
    assert WINDOW_DAYS == 14


def test_cv_only_sets_and_baseline_sets_unchanged():
    from build_dataset import BASE_FEATURES, CV_ONLY_SETS, FEATURE_SETS, LOCATION_FEATURES, UNVERIFIED_TIMING
    assert len(BASE_FEATURES) == 23
    assert FEATURE_SETS["v1_all_features"]["features"] == BASE_FEATURES
    assert set(FEATURE_SETS["v2_primary"]["features"]) == set(BASE_FEATURES) - set(UNVERIFIED_TIMING)
    for k in CV_ONLY_SETS:
        assert not set(FEATURE_SETS[k]["features"]) & set(UNVERIFIED_TIMING)
    assert not set(FEATURE_SETS["A_sleep_activity"]["features"]) & set(LOCATION_FEATURES)


def test_window_guard_raises_if_cutoff_not_before_survey():
    daily = _daily()
    d = pd.Timestamp("2019-04-21")
    labels = pd.DataFrame({"example_id": [0], "pid": ["p1"], "survey_date": [d], "cutoff_date": [d]})
    with pytest.raises(AssertionError, match="future-data leak"):
        window_stats(daily, labels)


def test_missing_days_are_not_zero_filled():
    daily = _daily()
    daily.loc[("p1", pd.Timestamp("2019-04-10")):("p1", pd.Timestamp("2019-04-19")), "steps"] = np.nan
    survey = pd.Timestamp("2019-04-21")
    labels = pd.DataFrame({"example_id": [0], "pid": ["p1"], "survey_date": [survey],
                           "cutoff_date": [survey - pd.Timedelta(days=1)]})
    out = window_stats(daily, labels).iloc[0]
    assert out["coverage_steps"] == pytest.approx(4 / 14)


def test_slope_needs_min_days():
    assert np.isnan(ols_slope(np.array([1.0, np.nan, 3.0] + [np.nan] * 11)))
    assert ols_slope(np.arange(14, dtype=float)) == pytest.approx(1.0)


def test_drop_sparse_constant_fit_on_train_only():
    Xtr = np.array([[1, 5, np.nan], [2, 5, np.nan], [3, 5, 1.0]])
    t = DropSparseOrConstant(max_missing=0.5).fit(Xtr)
    assert t.keep_.tolist() == [True, False, False]  # col1 constant, col2 67% missing
    assert t.transform(np.array([[9, 9, 9.0]])).shape == (1, 1)


def test_split_assign_detects_overlap():
    df = pd.DataFrame({"pid": ["a", "a", "b", "c"], "y_dep_subscale": [0, 1, 0, 1]})
    ok = assign(df, {"test_pids": ["c"], "train_fold_of_pid": {"a": 0, "b": 1}})
    assert set(ok.pid[ok.partition == "test"]) == {"c"}
    with pytest.raises(AssertionError):
        assign(df, {"test_pids": ["c"], "train_fold_of_pid": {"a": 0}})  # b has no fold


# ---- improvement round: temporal features -------------------------------------------
def test_temporal_features_window_halves_and_guard():
    from temporal_features import CANDIDATES, temporal_stats
    daily = _daily()
    survey = pd.Timestamp("2019-04-21")  # day index 20 -> window days 6..19
    ex = pd.DataFrame({"example_id": [0], "pid": ["p1"], "survey_date": [survey],
                       "cutoff_date": [survey - pd.Timedelta(days=1)]})
    r = temporal_stats(daily, ex).iloc[0]
    # recent week = days 13..19 (mean 16), prior week = days 6..12 (mean 9)
    assert r["steps_recent_minus_prior"] == pytest.approx(7.0)
    assert r["fitbit_longest_gap_days"] == 0 and r["fitbit_coverage_recent_minus_prior"] == 0
    assert r["_check_steps_mean"] == pytest.approx(12.5)
    assert set(CANDIDATES) <= set(r.index)
    with pytest.raises(AssertionError, match="future-data leak"):
        temporal_stats(daily, ex.assign(cutoff_date=survey))


def test_temporal_features_missing_days_not_zero_filled():
    from temporal_features import temporal_stats
    daily = _daily()
    # remove 5 of the 7 recent days of steps -> only 2 observed -> recent-minus-prior undefined
    daily.loc[("p1", pd.Timestamp("2019-04-14")):("p1", pd.Timestamp("2019-04-18")), ["steps", "sleep_asleep_min"]] = np.nan
    survey = pd.Timestamp("2019-04-21")
    ex = pd.DataFrame({"example_id": [0], "pid": ["p1"], "survey_date": [survey],
                       "cutoff_date": [survey - pd.Timedelta(days=1)]})
    r = temporal_stats(daily, ex).iloc[0]
    assert np.isnan(r["steps_recent_minus_prior"])
    assert r["fitbit_longest_gap_days"] == 5
    assert r["fitbit_coverage_recent_minus_prior"] == pytest.approx(2 / 7 - 1)


def test_improvement_configs_keep_baseline_features():
    from build_dataset import V2
    from improve_models import CONFIGS
    assert CONFIGS["A"]["features"] == list(V2) == CONFIGS["C"]["features"]
    assert CONFIGS["B"]["features"][:len(V2)] == list(V2) and CONFIGS["B"]["features"] == CONFIGS["D"]["features"]
    assert len(CONFIGS["B"]["features"]) == 26


def test_correlation_screen_is_fitted_on_training_rows_only():
    from preprocess import CorrelationScreen
    rng = np.random.default_rng(0)
    base = rng.normal(size=200)
    noise = rng.normal(size=200)
    # candidate duplicates the baseline column in rows 0-99 only, and is unrelated in 100-199
    cand = np.where(np.arange(200) < 100, base, noise)
    X = np.column_stack([base, cand])
    keep_a = CorrelationScreen(n_keep=1, limit=0.85).fit(X[:100]).keep_
    keep_b = CorrelationScreen(n_keep=1, limit=0.85).fit(X[100:]).keep_
    assert keep_a.tolist() == [True, False]   # redundant in this training part -> dropped
    assert keep_b.tolist() == [True, True]    # not redundant here -> kept
    assert CorrelationScreen(1).fit(X[:100]).transform(X[100:]).shape == (100, 1)
