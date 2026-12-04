"""Core logic of the local Streamlit demo (no Streamlit imports, so it can be unit-tested).

* Loads the FROZEN primary pipeline (outputs/frozen/y_dep_subscale__logistic_regression.joblib)
  after checking its SHA-256 against reports/runs/cross_year/frozen_pipeline.json. Nothing is
  refitted; preprocessing, weights, feature order and the 0.5 threshold are used as frozen.
* Builds the model's 21 inputs from an editable, SYNTHETIC 14-day history. The 11 window
  statistics come from the project's own feature code (build_dataset.window_stats). The 10
  GLOBEM `14dhist` summaries are re-created from the same synthetic days (the real ones are
  provided by GLOBEM/RAPIDS), except the three intraday bout summaries, which are entered
  directly because they cannot be derived from daily totals.
* Reads only aggregate result tables. No participant data is opened anywhere in this module.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from build_dataset import COVERAGE_SIGNAL, MIN_DAYS_FOR_SPREAD, WINDOW_DAYS, window_stats  # noqa: E402
from preprocess import output_feature_names  # noqa: E402

FROZEN_DIR = ROOT / "outputs" / "frozen"
RECORD_PATH = ROOT / "reports" / "runs" / "cross_year" / "frozen_pipeline.json"
RESULTS_PATH = ROOT / "reports" / "runs" / "cross_year" / "cross_year_results.csv"
MODEL_KEY = "y_dep_subscale__logistic_regression"
DUMMY_KEY = "y_dep_subscale__dummy"
TARGET = "y_dep_subscale"

# A fixed, fictional survey date: only the relative day offsets matter for the features.
SURVEY_DATE = pd.Timestamp("2001-01-15")
CUTOFF_DATE = SURVEY_DATE - pd.Timedelta(days=1)
DAYS = list(range(-WINDOW_DAYS, 0))  # -14 ... -1 (relative to the survey day)
MIN_COVERAGE = 0.5                   # config.yaml min_feature_coverage (coverage rule)

# ---- input schema -------------------------------------------------------------------------
# Daily synthetic columns, their units and allowed ranges (enforced in the editor and here).
DAILY_LIMITS = {
    "asleep_min": (0, 1080), "awake_min": (0, 300), "latency_min": (0, 120),
    "steps": (0, 60000),
    "screen_min": (0, 1440), "unlocks": (0, 1000), "night_screen_min": (0, 360),
}
BOUT_LIMITS = {"sedentary_bout_mean_min": (1.0, 300.0), "sedentary_bout_max_min": (1.0, 1440.0),
               "active_bout_mean_min": (0.5, 60.0)}

GROUP = {"Sleep": ["sleep_asleep_min_per_night", "sleep_inbed_min_per_night", "sleep_efficiency",
                   "sleep_latency_min", "sleep_awake_min_per_night", "sleep_asleep_min_daily_std",
                   "sleep_asleep_min_trend"],
         "Activity": ["steps_daily_mean", "steps_daily_std", "steps_trend", "sedentary_bout_mean_min",
                      "sedentary_bout_max_min", "active_bout_mean_min"],
         "Phone use": ["screen_min_daily_mean", "screen_min_daily_std", "screen_min_trend",
                       "unlocks_daily_mean", "screen_night_min_daily_mean"],
         "Coverage": ["coverage_sleep", "coverage_steps", "coverage_screen"]}
GROUP_OF = {f: g for g, fs in GROUP.items() for f in fs}

UNIT = {"sleep_asleep_min_per_night": "min/night", "sleep_inbed_min_per_night": "min/night",
        "sleep_efficiency": "score (0-100)", "sleep_latency_min": "min", "sleep_awake_min_per_night": "min/night",
        "sleep_asleep_min_daily_std": "min", "sleep_asleep_min_trend": "min per day",
        "steps_daily_mean": "steps/day", "steps_daily_std": "steps", "steps_trend": "steps/day per day",
        "sedentary_bout_mean_min": "min", "sedentary_bout_max_min": "min", "active_bout_mean_min": "min",
        "screen_min_daily_mean": "min/day", "screen_min_daily_std": "min", "screen_min_trend": "min/day per day",
        "unlocks_daily_mean": "unlocks/day", "screen_night_min_daily_mean": "min/day (12-6 am)",
        "coverage_sleep": "fraction of 14 days", "coverage_steps": "fraction of 14 days",
        "coverage_screen": "fraction of 14 days"}

_WS = "project code: build_dataset.window_stats"
SOURCE = {"sleep_asleep_min_per_night": "demo: mean over recorded nights (GLOBEM 14dhist stand-in)",
          "sleep_inbed_min_per_night": "demo: mean of asleep + awake + latency (14dhist stand-in)",
          "sleep_efficiency": "demo: mean of 100 x asleep / in bed (14dhist stand-in)",
          "sleep_latency_min": "demo: mean over recorded nights (14dhist stand-in)",
          "sleep_awake_min_per_night": "demo: mean over recorded nights (14dhist stand-in)",
          "steps_daily_mean": "demo: mean over recorded days (14dhist stand-in)",
          "steps_daily_std": "demo: SD over recorded days (14dhist stand-in)",
          "sedentary_bout_mean_min": "entered directly (intraday 14dhist summary)",
          "sedentary_bout_max_min": "entered directly (intraday 14dhist summary)",
          "active_bout_mean_min": "entered directly (intraday 14dhist summary)",
          **{f: _WS for f in ["sleep_asleep_min_daily_std", "sleep_asleep_min_trend", "steps_trend",
                              "screen_min_daily_mean", "screen_min_daily_std", "screen_min_trend",
                              "unlocks_daily_mean", "screen_night_min_daily_mean",
                              "coverage_sleep", "coverage_steps", "coverage_screen"]}}


# ---- frozen artifacts ---------------------------------------------------------------------
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_record() -> dict:
    return json.loads(RECORD_PATH.read_text())


def verify_hashes() -> pd.DataFrame:
    """Hash every frozen model file and compare with the recorded hash (nothing is modified)."""
    rec = frozen_record()
    rows = []
    for key, m in rec["models"].items():
        path = FROZEN_DIR / f"{key}.joblib"
        actual = sha256(path) if path.exists() else "not included in this repository"
        rows.append({"model file": path.name, "recorded sha256": m["sha256"], "current sha256": actual,
                     "unchanged": (actual == m["sha256"]) if path.exists() else None})
    return pd.DataFrame(rows)


def load_frozen(key: str = MODEL_KEY):
    rec = frozen_record()
    path = FROZEN_DIR / f"{key}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. This repository ships only the primary frozen model "
                                f"({MODEL_KEY}.joblib); restore it from Git (git checkout -- outputs/frozen) "
                                "or see README, Troubleshooting.")
    if sha256(path) != rec["models"][key]["sha256"]:
        raise RuntimeError(f"{path.name}: SHA-256 differs from frozen_pipeline.json; refusing to load.")
    pipe = joblib.load(path)
    assert list(pipe.feature_names_in_) == rec["features"], "feature schema differs from the frozen record"
    return pipe


def features() -> list[str]:
    return list(frozen_record()["features"])


# ---- synthetic example --------------------------------------------------------------------
def baseline_history() -> tuple[pd.DataFrame, dict]:
    """The starting SYNTHETIC example: a fixed random seed, values in plausible ranges.
    Not derived from, and not resembling, any participant record."""
    rng = np.random.default_rng(20261201)
    n = WINDOW_DAYS
    h = pd.DataFrame({"day": DAYS})
    h["sleep_recorded"] = True
    h["asleep_min"] = np.round(rng.normal(415, 45, n)).clip(240, 600)
    h["awake_min"] = np.round(rng.normal(27, 7, n)).clip(5, 80)
    h["latency_min"] = 0.0
    h["steps_recorded"] = True
    h["steps"] = np.round(rng.normal(7800, 2600, n), -1).clip(1500, 20000)
    h["phone_recorded"] = True
    h["screen_min"] = np.round(rng.normal(280, 70, n)).clip(60, 700)
    h["unlocks"] = np.round(rng.normal(90, 18, n)).clip(20, 250)
    h["night_screen_min"] = np.round(rng.normal(55, 25, n)).clip(0, 200)
    h["night_screen_min"] = np.minimum(h["night_screen_min"], h["screen_min"])
    # a little realistic missingness: one night without a main-sleep record
    h.loc[h.day == -9, "sleep_recorded"] = False
    bouts = {"sedentary_bout_mean_min": 27.0, "sedentary_bout_max_min": 760.0, "active_bout_mean_min": 3.0}
    return h, bouts


def clean_history(h: pd.DataFrame, bouts: dict) -> tuple[pd.DataFrame, dict, list[str]]:
    """Enforce the documented constraints; return notes for anything that was adjusted."""
    h = h.copy().reset_index(drop=True)
    notes = []
    for c in ["sleep_recorded", "steps_recorded", "phone_recorded"]:
        h[c] = h[c].fillna(False).astype(bool)
    for c, (lo, hi) in DAILY_LIMITS.items():
        v = pd.to_numeric(h[c], errors="coerce")
        if ((v < lo) | (v > hi)).any():
            notes.append(f"`{c}` clipped to [{lo}, {hi}]")
        h[c] = v.clip(lo, hi)
    for c in ["steps", "unlocks"]:
        h[c] = h[c].round()
    over = h["night_screen_min"] > h["screen_min"]
    if over.any():
        notes.append("night screen time cannot exceed total screen time; set equal on "
                     f"{int(over.sum())} day(s)")
        h.loc[over, "night_screen_min"] = h.loc[over, "screen_min"]
    tot = h["asleep_min"] + h["awake_min"] + h["latency_min"]
    if (tot > 1440).any():
        notes.append("asleep + awake + latency cannot exceed 1440 min; asleep reduced")
        h.loc[tot > 1440, "asleep_min"] = 1440 - h["awake_min"] - h["latency_min"]
    b = {}
    for k, (lo, hi) in BOUT_LIMITS.items():
        b[k] = float(np.clip(bouts[k], lo, hi))
    if b["sedentary_bout_max_min"] < b["sedentary_bout_mean_min"]:
        notes.append("longest sedentary bout cannot be shorter than the mean bout; set equal")
        b["sedentary_bout_max_min"] = b["sedentary_bout_mean_min"]
    # a recorded day needs a value; an unrecorded day's values are ignored
    for flag, cols in [("sleep_recorded", ["asleep_min", "awake_min", "latency_min"]),
                       ("steps_recorded", ["steps"]),
                       ("phone_recorded", ["screen_min", "unlocks", "night_screen_min"])]:
        blank = h[flag] & h[cols].isna().any(axis=1)
        if blank.any():
            notes.append(f"{int(blank.sum())} day(s) marked as recorded but with an empty value "
                         f"treated as not recorded ({flag})")
            h.loc[blank, flag] = False
    return h, b, notes


def daily_signals(h: pd.DataFrame) -> pd.DataFrame:
    """Synthetic history -> the daily signal table that build_dataset.window_stats expects."""
    d = pd.DataFrame({"pid": "synthetic", "date": SURVEY_DATE + pd.to_timedelta(h["day"], unit="D")})
    nan = np.nan
    d["sleep_asleep_min"] = np.where(h.sleep_recorded, h.asleep_min, nan)
    d["steps"] = np.where(h.steps_recorded, h.steps, nan)
    d["screen_min"] = np.where(h.phone_recorded, h.screen_min, nan)
    d["unlocks"] = np.where(h.phone_recorded, h.unlocks, nan)
    d["screen_night_min"] = np.where(h.phone_recorded, h.night_screen_min, nan)
    # location is not a model input in v2_primary; window_stats still expects the columns
    for c in ["loc_distance_m", "loc_logvariance", "loc_static_ratio"]:
        d[c] = nan
    return d.set_index(["pid", "date"])


def features_from_history(h: pd.DataFrame, bouts: dict) -> pd.DataFrame:
    """One model-input row (all 21 frozen features, frozen order) from a synthetic history."""
    h, bouts, _ = clean_history(h, bouts)
    labels = pd.DataFrame({"example_id": [0], "pid": ["synthetic"], "survey_date": [SURVEY_DATE],
                           "cutoff_date": [CUTOFF_DATE]})
    W = window_stats(daily_signals(h), labels).iloc[0]
    row = {k: W[k] for k in W.index if k != "example_id"}
    s = h[h.sleep_recorded]
    inbed = s.asleep_min + s.awake_min + s.latency_min
    row["sleep_asleep_min_per_night"] = s.asleep_min.mean()
    row["sleep_inbed_min_per_night"] = inbed.mean()
    row["sleep_efficiency"] = (100 * s.asleep_min / inbed.replace(0, np.nan)).mean()
    row["sleep_latency_min"] = s.latency_min.mean()
    row["sleep_awake_min_per_night"] = s.awake_min.mean()
    st = h[h.steps_recorded]
    row["steps_daily_mean"] = st.steps.mean()
    row["steps_daily_std"] = st.steps.std() if len(st) >= 2 else np.nan
    for k, v in bouts.items():  # intraday summaries exist only when the Fitbit recorded steps
        row[k] = v if len(st) else np.nan
    X = pd.DataFrame([row])[features()].astype(float)
    return X


def coverage_ok(X: pd.DataFrame) -> bool:
    r = X.iloc[0]
    return bool(max(r.coverage_sleep, r.coverage_steps) >= MIN_COVERAGE and r.coverage_screen >= MIN_COVERAGE)


# ---- prediction and transparent step-by-step arithmetic -----------------------------------
def score(pipe, X: pd.DataFrame) -> float:
    """Exactly what the frozen evaluation used: predict_proba(...)[:, 1] (threshold applied separately)."""
    return float(pipe.predict_proba(X)[:, 1][0])


def threshold() -> float:
    return float(frozen_record()["threshold"])


def explain(pipe, X: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Re-trace the fitted pipeline step by step for one row, and check it equals predict_proba."""
    names_in = list(pipe.feature_names_in_)
    steps = pipe.named_steps
    a0 = steps["inf_to_nan"].transform(X)
    a1 = steps["drop_sparse_constant"].transform(a0)
    a2 = steps["impute"].transform(a1)
    a3 = steps["scale"].transform(a2)
    clf = steps["clf"]
    names = output_feature_names(pipe, names_in)
    kept = np.asarray(names_in)[steps["drop_sparse_constant"].keep_]
    n_kept = len(kept)
    imp = steps["impute"]
    sc = steps["scale"]
    raw = list(a1[0]) + [np.nan] * (len(names) - n_kept)
    t = pd.DataFrame({
        "model column": names,
        "input value": raw,
        "missing in input": [bool(np.isnan(v)) if i < n_kept else None for i, v in enumerate(raw)],
        "training median (imputation)": list(imp.statistics_) + [None] * (len(names) - n_kept),
        "after imputation / indicator": a2[0],
        "training mean (scaler)": sc.mean_,
        "training SD (scaler)": sc.scale_,
        "scaled value z": a3[0],
        "coefficient": clf.coef_[0],
        "contribution (coef x z)": clf.coef_[0] * a3[0],
    })
    logit = float(clf.intercept_[0] + t["contribution (coef x z)"].sum())
    p_manual = 1 / (1 + np.exp(-logit))
    p_pipe = score(pipe, X)
    assert abs(p_manual - p_pipe) < 1e-10, "manual re-trace disagrees with the pipeline"
    return t, {"intercept": float(clf.intercept_[0]), "logit": logit, "score": p_pipe}


def results() -> pd.DataFrame:
    """Saved aggregate Year 4 results (one row per model; no participant rows)."""
    return pd.read_csv(RESULTS_PATH)
