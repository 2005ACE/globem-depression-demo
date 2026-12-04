"""Cross-year evaluation of the FROZEN pipeline (protocol: docs/cross_year_protocol.md).

Two stages, run separately:

  ../.venv/bin/python -W ignore cross_year_eval.py freeze
      Builds Year 3 training examples, checks schemas, fits the frozen specification on
      Year 2 (all participants) + Year 3, saves the fitted pipelines locally, and writes
      reports/runs/cross_year/frozen_pipeline.json (hashes, settings, aggregate counts).
      Reads Year 4 feature-file HEADERS only; no Year 4 labels or values.

  ../.venv/bin/python -W ignore cross_year_eval.py evaluate --confirm-protocol
      Builds Year 4 examples and scores the frozen pipelines ONCE. Refuses to run if results
      already exist or if the frozen files' hashes changed.

Reported as cross-year performance on a later cohort with possible returning-participant
overlap, NOT as generalization to entirely new people.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix

from build_dataset import FEATURE_SETS, build, features_for
from common import PROJECT_ROOT, feature_path, load_config, read_header, save_json
from evaluate import THRESHOLD, metrics, participant_bootstrap
from train import model_specs

warnings.filterwarnings("ignore")

TRAIN_YEARS = ["INS-W_2", "INS-W_3"]
EVAL_YEAR = "INS-W_4"
FEATURE_SET = "v2_primary"
# Frozen hyperparameters: chosen by participant-grouped CV on Year 2 training participants
# (baseline v2 runs; confirmed by the location comparison, variant C_v2_primary).
FROZEN = {
    "y_dep_subscale": {"role": "primary", "model": "logistic_regression",
                       "params": {"clf__C": 0.01, "clf__class_weight": "balanced"}},
    "y_phq4_total": {"role": "secondary", "model": "logistic_regression",
                     "params": {"clf__C": 10, "clf__class_weight": "balanced"}},
}


def sha256(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def git_head() -> str:
    r = subprocess.run(["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(PROJECT_ROOT), "status", "--porcelain", "src"],
                           capture_output=True, text=True).stdout.strip()
    return r.stdout.strip() + ("+uncommitted-src-changes" if dirty else "")


def year_examples(cfg, year):
    path = cfg["outputs_dir"] / f"examples_{year}.parquet"
    if year == cfg["year"]:
        return pd.read_parquet(path)
    df, log = build(cfg, year)
    df.to_parquet(path, index=False)
    pd.DataFrame(log).to_csv(cfg["reports_dir"] / "runs" / "cross_year" / f"exclusions_{year}.csv", index=False)
    return df


def dirs(cfg):
    out = cfg["reports_dir"] / "runs" / "cross_year"
    mdir = cfg["outputs_dir"] / "frozen"
    out.mkdir(parents=True, exist_ok=True); mdir.mkdir(parents=True, exist_ok=True)
    return out, mdir


def freeze(cfg):
    out, mdir = dirs(cfg)
    if (out / "frozen_pipeline.json").exists():
        raise SystemExit(f"{out / 'frozen_pipeline.json'} exists; the frozen pipeline is never refitted in place.")
    feats = features_for(FEATURE_SET)
    # Year 4: schema check from headers only (no labels, no values)
    needed = {}
    from build_dataset import DAILY_SIGNALS, HIST_FEATURES
    for mod in ["sleep", "steps", "screen"]:
        cols = set(read_header(feature_path(cfg, mod, EVAL_YEAR)))
        need = set(HIST_FEATURES.get(mod, {})) | set(DAILY_SIGNALS[mod])
        needed[mod] = sorted(need - cols)
    assert not any(needed.values()), f"Year 4 is missing required columns: {needed}"

    parts = []
    for y in TRAIN_YEARS:
        d = year_examples(cfg, y)
        assert d[feats].shape[1] == len(feats)
        parts.append(d.assign(year=y))
    train = pd.concat(parts, ignore_index=True)
    specs = model_specs(cfg)
    record = {"feature_set": FEATURE_SET, "features": feats, "train_years": TRAIN_YEARS,
              "eval_year": EVAL_YEAR, "threshold": THRESHOLD, "code_commit": git_head(),
              "window": "[survey-14, survey-1]; 14dhist at survey-1 + daily stats over the same days",
              "coverage_rule": f">= {cfg['min_feature_coverage']:.0%} of days Fitbit (sleep or steps) AND phone screen",
              "training_counts": {y: {"examples": int((train.year == y).sum()),
                                      "participants": int(train.loc[train.year == y, "pid"].nunique())}
                                  for y in TRAIN_YEARS},
              "models": {}}
    for target, spec in FROZEN.items():
        y = train[target].astype(int)
        for name, est in [(spec["model"], clone(specs[spec["model"]][0]).set_params(**spec["params"])),
                          ("dummy", clone(specs["dummy"][0]))]:
            est.fit(train[feats], y)
            path = mdir / f"{target}__{name}.joblib"
            joblib.dump(est, path)
            record["models"][f"{target}__{name}"] = {
                "role": spec["role"] if name != "dummy" else "baseline", "model": name,
                "params": {k.replace("clf__", ""): v for k, v in spec["params"].items()} if name != "dummy" else {"strategy": "prior"},
                "train_prevalence": round(float(y.mean()), 4), "sha256": sha256(path)}
    save_json(record, out / "frozen_pipeline.json")
    print(json.dumps({k: v for k, v in record.items() if k not in ("features",)}, indent=1, default=str))


def evaluate(cfg):
    out, mdir = dirs(cfg)
    res_path = out / "cross_year_results.csv"
    if res_path.exists():
        raise SystemExit("Cross-year results already exist; the protocol allows a single evaluation.")
    rec = json.loads((out / "frozen_pipeline.json").read_text())
    feats = rec["features"]
    for key, m in rec["models"].items():
        assert sha256(mdir / f"{key}.joblib") == m["sha256"], f"frozen model changed: {key}"
    test = year_examples(cfg, EVAL_YEAR).reset_index(drop=True)
    rows = []
    for key, m in rec["models"].items():
        target = key.split("__")[0]
        est = joblib.load(mdir / f"{key}.joblib")
        y = test[target].astype(int).to_numpy()
        p = est.predict_proba(test[feats])[:, 1]
        mt = metrics(y, p)
        ci = participant_bootstrap(test, y, p, cfg["n_bootstrap"], cfg["random_seed"])
        tn, fp, fn, tp = confusion_matrix(y, (p >= THRESHOLD).astype(int), labels=[0, 1]).ravel()
        r = {"target": target, "role": m["role"], "model": m["model"],
             "eval_year": EVAL_YEAR, "examples": len(test), "participants": int(test.pid.nunique()),
             "prevalence": round(float(y.mean()), 4)}
        for k in ["balanced_accuracy", "roc_auc", "average_precision", "precision", "recall", "f1"]:
            r[k] = round(mt[k], 4)
            r[f"{k}_95ci"] = f"[{ci[k][0]:.3f}, {ci[k][1]:.3f}]"
        r.update(accuracy=round(mt["accuracy"], 4), TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))
        rows.append(r)
    pd.DataFrame(rows).to_csv(res_path, index=False)
    print(pd.DataFrame(rows).T.to_string())


def reproduce(cfg):
    """Reproduction check (never in original mode): refit the frozen specification from Years 2-3
    with the current code into the reproduction directories, score Year 4 once there, and compare
    with the committed original record. No settings are chosen or changed; this re-computes the
    already-reported result to check that the code reproduces it."""
    if cfg["mode"] == "original":
        raise SystemExit("reproduce runs only with a non-original config (e.g. GLOBEM_CONFIG=config.reproduce.yaml)")
    freeze(cfg)
    evaluate(cfg)
    orig_dir = PROJECT_ROOT / "reports" / "runs" / "cross_year"
    new_dir = cfg["reports_dir"] / "runs" / "cross_year"
    o, n = json.loads((orig_dir / "frozen_pipeline.json").read_text()), json.loads((new_dir / "frozen_pipeline.json").read_text())
    checks = {"features identical": o["features"] == n["features"],
              "training counts identical": o["training_counts"] == n["training_counts"],
              "model settings identical": {k: v["params"] for k, v in o["models"].items()} == {k: v["params"] for k, v in n["models"].items()},
              "model file hashes identical": {k: v["sha256"] for k, v in o["models"].items()} == {k: v["sha256"] for k, v in n["models"].items()}}
    ro, rn = pd.read_csv(orig_dir / "cross_year_results.csv"), pd.read_csv(new_dir / "cross_year_results.csv")
    num = ro.select_dtypes("number").columns
    checks["Year 4 metrics identical (numeric columns, 4 d.p.)"] = bool(np.allclose(ro[num], rn[num], atol=1e-4))
    checks["Year 4 bootstrap CIs identical"] = bool((ro.filter(like="_95ci") == rn.filter(like="_95ci")).all().all())
    for k, v in checks.items():
        print(f"{'OK ' if v else 'DIFF'} {k}")
    save_json(checks, new_dir / "reproduction_check.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["freeze", "evaluate", "reproduce"])
    ap.add_argument("--confirm-protocol", action="store_true")
    a = ap.parse_args()
    cfg = load_config(writes=f"cross_year_eval {a.stage}" if a.stage == "freeze" else None)
    assert FEATURE_SET in FEATURE_SETS
    if a.stage == "freeze":
        freeze(cfg)
    elif a.stage == "reproduce":
        reproduce(cfg)
    else:
        if not a.confirm_protocol:
            raise SystemExit("Read docs/cross_year_protocol.md, then pass --confirm-protocol.")
        evaluate(cfg)


if __name__ == "__main__":
    main()
