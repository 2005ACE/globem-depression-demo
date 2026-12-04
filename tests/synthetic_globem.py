"""Generate a tiny SYNTHETIC dataset with the GLOBEM folder layout and the column names this
project reads. It contains no real participant data and needs no PhysioNet access.

    python tests/synthetic_globem.py /tmp/synthetic_globem

Values are random (with a weak built-in sleep signal), so model scores mean nothing. The only
purpose is to check that the pipeline runs end to end.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from build_dataset import DAILY_SIGNALS, HIST_FEATURES  # noqa: E402

YEARS = {"INS-W_2": "2019-04-01", "INS-W_3": "2020-04-01", "INS-W_4": "2021-04-01"}
N_DAYS = 97


def make_year(root: Path, year: str, start: str, n_participants: int, rng: np.random.Generator):
    days = pd.date_range(start, periods=N_DAYS)
    feat = {m: [] for m in ["sleep", "steps", "screen", "location"]}
    surveys, platform = [], []
    for i in range(n_participants):
        pid = f"SYN{year[-1]}_{i:03d}"
        trait = rng.normal()                                   # person-level tendency
        observed = rng.random(N_DAYS) > rng.uniform(0.05, 0.6)  # some low-coverage participants
        sleep = np.where(observed, rng.normal(420 - 20 * trait, 60 + 15 * max(trait, 0), N_DAYS), np.nan)
        steps = np.where(observed, rng.normal(8000, 2500, N_DAYS).clip(0), np.nan)
        phone = rng.random(N_DAYS) > 0.1
        screen = np.where(phone, rng.gamma(4, 50, N_DAYS), np.nan)
        base = pd.DataFrame({"pid": pid, "date": days.strftime("%Y-%m-%d")})
        roll = lambda v, f: pd.Series(v).rolling(14, min_periods=1).agg(f).to_numpy()
        s = base.copy()
        for col in HIST_FEATURES["sleep"]:
            s[col] = roll(sleep, "mean") * (0.9 + 0.1 * rng.random())
        s[list(DAILY_SIGNALS["sleep"])[0]] = sleep
        feat["sleep"].append(s)
        st = base.copy()
        for col in HIST_FEATURES["steps"]:
            st[col] = roll(steps, "std" if "std" in col else "mean")
        st[list(DAILY_SIGNALS["steps"])[0]] = steps
        feat["steps"].append(st)
        sc = base.copy()
        for col in HIST_FEATURES["screen"]:
            sc[col] = rng.gamma(2, 2, N_DAYS)
        cols = list(DAILY_SIGNALS["screen"])
        sc[cols[0]], sc[cols[1]], sc[cols[2]] = screen, np.where(phone, rng.poisson(60, N_DAYS), np.nan), screen * 0.1
        feat["screen"].append(sc)
        lo = base.copy()
        for col in DAILY_SIGNALS["location"]:
            lo[col] = np.where(phone, rng.gamma(2, 2000, N_DAYS), np.nan)
        feat["location"].append(lo)
        for d in range(14, N_DAYS, 7):                          # weekly PHQ-4 surveys
            dep_items = int(np.clip(round(rng.normal(1.3 + 0.8 * trait, 1.2)), 0, 6))
            phq4 = dep_items + int(rng.integers(0, 4))
            surveys.append({"pid": pid, "date": days[d].strftime("%Y-%m-%d"), "phq4": phq4, "dep": phq4 > 2,
                            "BDI2": np.nan, "dep_weekly_subscale": dep_items >= 3,
                            "anx_weekly_subscale": phq4 - dep_items >= 3, "dep_weeklysubscale_endterm_merged": np.nan})
        surveys.append({"pid": pid, "date": days[-1].strftime("%Y-%m-%d"), "phq4": np.nan, "dep": np.nan,
                        "BDI2": int(rng.integers(0, 30)), "dep_weekly_subscale": np.nan,  # end-term BDI-II row
                        "anx_weekly_subscale": np.nan, "dep_weeklysubscale_endterm_merged": np.nan})
        platform.append({"pid": pid, "platform": "ios" if rng.random() < 0.6 else "android"})
    for sub in ["FeatureData", "SurveyData", "ParticipantsInfoData"]:
        (root / year / sub).mkdir(parents=True, exist_ok=True)
    for m, parts in feat.items():
        pd.concat(parts, ignore_index=True).to_csv(root / year / "FeatureData" / f"{m}.csv")
    pd.DataFrame(surveys).to_csv(root / year / "SurveyData" / "dep_weekly.csv")
    pd.DataFrame(platform).to_csv(root / year / "ParticipantsInfoData" / "platform.csv", index=False)


def make(root: Path, n_participants: int = 40, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    for year, start in YEARS.items():
        make_year(root, year, start, n_participants, rng)
    return root


if __name__ == "__main__":
    out = make(Path(sys.argv[1] if len(sys.argv) > 1 else "synthetic_globem"))
    print("synthetic GLOBEM-like data written to", out)
