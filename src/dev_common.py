"""Development data for the improvement round (docs/improvement_plan.md).

Only two development sets exist, each validated separately with participant-grouped folds:
  * INS-W_2: the ORIGINAL Year 2 training participants (168) and their existing 5 CV folds.
    The 43 held-out Year 2 test participants are removed first and never used.
  * INS-W_3: all eligible Year 3 examples (133 participants), 5 new participant-grouped
    folds (StratifiedGroupKFold, seed 42), created once and persisted locally.
Year 4 is never loaded here (hard guard). Fold files contain participant IDs, so they live in
outputs/ (git-ignored).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from common import save_json
from split import assign, load_split

DEV_YEARS = ["INS-W_2", "INS-W_3"]
TARGET = "y_dep_subscale"
FORBIDDEN_YEAR = "INS-W_4"


def _guard(year: str):
    assert year != FORBIDDEN_YEAR, "Year 4 must not be used in this round"
    assert year in DEV_YEARS, year


def year3_fold_path(cfg):
    return cfg["outputs_dir"] / "dev_folds_INS-W_3.json"


def make_year3_folds(df: pd.DataFrame, seed: int, n_folds: int) -> dict:
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_of = {}
    for k, (_, va) in enumerate(sgkf.split(df, df[TARGET], df["pid"])):
        for p in df.iloc[va].pid.unique():
            fold_of[p] = k
    return {"seed": seed, "n_folds": n_folds, "fold_of_pid": fold_of}


def load_dev(cfg, year: str) -> pd.DataFrame:
    """Return development examples with a `dev_fold` column (0..4)."""
    _guard(year)
    df = pd.read_parquet(cfg["outputs_dir"] / f"examples_{year}.parquet")
    if year == "INS-W_2":
        d = assign(df, load_split(cfg))
        d = d[d.partition == "train"].drop(columns=["partition"]).rename(columns={"cv_fold": "dev_fold"})
        if cfg.get("expected_counts", True):   # real GLOBEM data (disabled for synthetic smoke data)
            assert len(d) == 1345 and d.pid.nunique() == 168, "unexpected Year 2 training set"
    else:
        path = year3_fold_path(cfg)
        if path.exists():
            folds = json.loads(path.read_text())
        else:
            folds = make_year3_folds(df, cfg["random_seed"], cfg["n_cv_folds"])
            save_json(folds, path)
        d = df.copy()
        d["dev_fold"] = d.pid.map(folds["fold_of_pid"])
        assert d.dev_fold.notna().all(), "Year 3 example without a fold"
        d["dev_fold"] = d.dev_fold.astype(int)
    assert d.groupby("pid").dev_fold.nunique().max() == 1, "participant split across folds"
    return d.reset_index(drop=True)


def fold_indices(d: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    f = d.dev_fold.to_numpy()
    for k in sorted(np.unique(f)):
        tr, va = np.where(f != k)[0], np.where(f == k)[0]
        assert not set(d.pid.iloc[tr]) & set(d.pid.iloc[va]), "participant leak across folds"
        out.append((tr, va))
    return out


def fold_summary(d: pd.DataFrame, year: str) -> pd.DataFrame:
    rows = [{"year": year, "fold": int(k), "participants": g.pid.nunique(), "examples": len(g),
             "positives": int(g[TARGET].sum()), "prevalence": round(g[TARGET].mean(), 4)}
            for k, g in d.groupby("dev_fold")]
    return pd.DataFrame(rows)
