"""Step 4 - Participant-level train/test split and grouped CV folds (created once, persisted).

Run:  .venv/bin/python src/split.py

* ~20% of participants -> held-out test set (StratifiedGroupKFold, one fold of five).
* Remaining participants -> 5 participant-grouped CV folds for model selection.
* Stratification uses the primary target so class balance is similar across partitions.
* The split file holds participant IDs, so it is saved under outputs/ (git-ignored).
  If the split file already exists it is reused, never regenerated (use --force to override).
"""
from __future__ import annotations

import argparse

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from common import load_config, save_json
import json

PRIMARY_TARGET = "y_dep_subscale"


def split_path(cfg):
    return cfg["outputs_dir"] / f"split_{cfg['year']}.json"


def make_split(df: pd.DataFrame, seed: int, n_folds: int) -> dict:
    y, g = df[PRIMARY_TARGET], df["pid"]
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)  # 1/5 = 20%
    train_idx, test_idx = next(outer.split(df, y, g))
    test_pids = sorted(df.iloc[test_idx].pid.unique())
    tr = df.iloc[train_idx]
    inner = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_of = {}
    for k, (_, va) in enumerate(inner.split(tr, tr[PRIMARY_TARGET], tr["pid"])):
        for p in tr.iloc[va].pid.unique():
            fold_of[p] = k
    return {"seed": seed, "n_folds": n_folds, "test_pids": test_pids, "train_fold_of_pid": fold_of}


def load_split(cfg) -> dict:
    with open(split_path(cfg)) as f:
        return json.load(f)


def assign(df: pd.DataFrame, split: dict) -> pd.DataFrame:
    df = df.copy()
    test = set(split["test_pids"])
    df["partition"] = ["test" if p in test else "train" for p in df.pid]
    df["cv_fold"] = df.pid.map(split["train_fold_of_pid"]).fillna(-1).astype(int)
    # --- checks ---
    tr_p, te_p = set(df.pid[df.partition == "train"]), set(df.pid[df.partition == "test"])
    assert not tr_p & te_p, "participant overlap between train and test"
    assert (df.loc[df.partition == "train", "cv_fold"] >= 0).all(), "training row without a CV fold"
    assert df.groupby("pid").cv_fold.nunique().max() == 1, "participant split across CV folds"
    return df


def describe(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, d in [("train (all folds)", df[df.partition == "train"]), ("test", df[df.partition == "test"])] + \
            [(f"cv fold {k}", df[df.cv_fold == k]) for k in sorted(df.cv_fold[df.cv_fold >= 0].unique())]:
        rows.append({"partition": name, "participants": d.pid.nunique(), "examples": len(d),
                     "positives_dep_subscale": int(d.y_dep_subscale.sum()),
                     "prevalence_dep_subscale": round(d.y_dep_subscale.mean(), 4),
                     "prevalence_phq4_total": round(d.y_phq4_total.mean(), 4)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="regenerate the split (avoid!)")
    args = ap.parse_args()
    cfg = load_config(writes="split")
    df = pd.read_parquet(cfg["outputs_dir"] / f"examples_{cfg['year']}.parquet")
    if split_path(cfg).exists() and not args.force:
        print("split exists; reusing", split_path(cfg).name)
        split = load_split(cfg)
    else:
        split = make_split(df, cfg["random_seed"], cfg["n_cv_folds"])
        save_json(split, split_path(cfg))
    d = assign(df, split)
    tab = describe(d)
    tab.to_csv(cfg["reports_dir"] / "tables" / f"split_summary_{cfg['year']}.csv", index=False)
    print(tab.to_string(index=False))
    print("test participant share:", round(d[d.partition == "test"].pid.nunique() / d.pid.nunique(), 3))


if __name__ == "__main__":
    main()
