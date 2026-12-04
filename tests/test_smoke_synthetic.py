"""End-to-end smoke test on SYNTHETIC data (no GLOBEM files needed).

Runs the real scripts (build -> split -> train -> evaluate -> cross-year freeze/evaluate ->
temporal features -> nested comparison) with a temporary config in "smoke" mode, which can only
write inside a temporary folder. It checks that everything runs and writes the expected files;
the scores themselves are meaningless.
"""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from synthetic_globem import make  # noqa: E402


@pytest.fixture(scope="module")
def smoke_env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("smoke")
    data = make(tmp / "data", n_participants=40)
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    cfg.update(mode="smoke", data_root=str(data), outputs_dir=str(tmp / "outputs"),
               reports_dir=str(tmp / "reports"), n_bootstrap=50, n_jobs=2, expected_counts=False)
    (tmp / "config.smoke.yaml").write_text(yaml.safe_dump(cfg))
    env = {**os.environ, "GLOBEM_CONFIG": str(tmp / "config.smoke.yaml"), "PYTHONWARNINGS": "ignore"}
    env.pop("GLOBEM_ALLOW_OVERWRITE", None)
    before = _snapshot()
    yield tmp, env
    assert _snapshot() == before, "smoke test modified the original reports/ or outputs/"


def _snapshot():
    """(path, size, mtime) of every file in the original reports/ and outputs/ folders."""
    files = [f for d in ("reports", "outputs") if (ROOT / d).exists() for f in (ROOT / d).rglob("*") if f.is_file()]
    return {(str(f), f.stat().st_size, f.stat().st_mtime_ns) for f in files}


def run(env, *args):
    r = subprocess.run([sys.executable, "-W", "ignore", *args], cwd=ROOT / "src", env=env,
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, f"{args} failed:\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}"
    return r.stdout


def test_end_to_end_on_synthetic_data(smoke_env):
    tmp, env = smoke_env
    run(env, "build_dataset.py")
    ex = pd.read_parquet(tmp / "outputs" / "examples_INS-W_2.parquet")
    assert len(ex) > 100 and ex.pid.str.startswith("SYN").all()
    assert (ex.survey_date - ex.cutoff_date).dt.days.eq(1).all()
    run(env, "split.py")
    run(env, "train.py", "--target", "y_dep_subscale", "--feature-set", "v2_primary")
    run(env, "evaluate.py", "--target", "y_dep_subscale", "--feature-set", "v2_primary")
    mc = pd.read_csv(tmp / "reports" / "runs" / "v2_primary" / "tables" / "model_comparison_y_dep_subscale.csv")
    assert set(mc.model) == {"dummy", "logistic_regression", "random_forest"}
    run(env, "cross_year_eval.py", "freeze")
    run(env, "cross_year_eval.py", "evaluate", "--confirm-protocol")
    cy = pd.read_csv(tmp / "reports" / "runs" / "cross_year" / "cross_year_results.csv")
    assert len(cy) == 4 and cy.balanced_accuracy.between(0, 1).all()
    run(env, "temporal_features.py")
    run(env, "improve_compare.py", "--screening", "in_fold")
    s = pd.read_csv(tmp / "reports" / "runs" / "improvement" / "comparison_in_fold_screening" / "tables" / "summary.csv")
    assert set(s.config) == {"A", "B", "C", "D"}


def test_guards_refuse_second_runs(smoke_env):
    tmp, env = smoke_env
    r = subprocess.run([sys.executable, "-W", "ignore", "cross_year_eval.py", "evaluate", "--confirm-protocol"],
                       cwd=ROOT / "src", env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "single evaluation" in (r.stdout + r.stderr)
    r = subprocess.run([sys.executable, "-W", "ignore", "cross_year_eval.py", "freeze"],
                       cwd=ROOT / "src", env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "never refitted" in (r.stdout + r.stderr)


def test_original_record_is_write_protected():
    env = {**os.environ}
    env.pop("GLOBEM_CONFIG", None); env.pop("GLOBEM_ALLOW_OVERWRITE", None)
    if not (ROOT / "reports" / "runs" / "cross_year" / "cross_year_results.csv").exists():
        pytest.skip("original record not present")
    r = subprocess.run([sys.executable, "-W", "ignore", "train.py"], cwd=ROOT / "src", env=env,
                       capture_output=True, text=True)
    assert r.returncode != 0 and "refusing to write into the original results" in (r.stdout + r.stderr)


def test_non_original_mode_cannot_target_original_dirs(tmp_path):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    cfg.update(mode="reproduce", outputs_dir="outputs", reports_dir="reports")
    p = tmp_path / "bad.yaml"; p.write_text(yaml.safe_dump(cfg))
    sys.path.insert(0, str(ROOT / "src"))
    from common import load_config
    with pytest.raises(SystemExit):
        load_config(p)
