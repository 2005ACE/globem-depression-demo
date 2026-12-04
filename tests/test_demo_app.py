"""Checks for the local Streamlit demo (app/). Synthetic inputs only.

Uses the primary frozen model committed in outputs/frozen/ (the only fitted model in the repository).
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import demo_core as core  # noqa: E402

pytestmark = pytest.mark.skipif(not (core.FROZEN_DIR / f"{core.MODEL_KEY}.joblib").exists(),
                                reason="primary frozen model file missing (see README, Troubleshooting)")


def _independent_pipeline():
    """Load the frozen file the same way src/cross_year_eval.py did, bypassing demo_core."""
    return joblib.load(ROOT / "outputs" / "frozen" / f"{core.MODEL_KEY}.joblib")


def _random_history(seed):
    h, b = core.baseline_history()
    rng = np.random.default_rng(seed)
    h["asleep_min"] = rng.uniform(200, 600, 14).round()
    h["steps"] = rng.uniform(500, 20000, 14).round(-1)
    h["unlocks"] = rng.uniform(10, 250, 14).round()
    for c in ["sleep_recorded", "steps_recorded", "phone_recorded"]:
        h[c] = rng.random(14) > 0.25
    b = {"sedentary_bout_mean_min": rng.uniform(10, 60), "sedentary_bout_max_min": rng.uniform(300, 1200),
         "active_bout_mean_min": rng.uniform(1, 8)}
    return h, b


def test_frozen_hashes_unchanged():
    """The primary model must be present and byte-identical to the frozen record; any other frozen
    model that happens to exist locally must match too (only the primary one is in the repository)."""
    hv = core.verify_hashes()
    assert len(hv) == 4
    primary = hv[hv["model file"] == f"{core.MODEL_KEY}.joblib"].iloc[0]
    assert primary["unchanged"] is True
    assert hv["unchanged"].dropna().all()


def test_schema_and_threshold_are_frozen():
    rec = core.frozen_record()
    pipe = core.load_frozen()
    assert list(pipe.feature_names_in_) == rec["features"] == core.features()
    assert core.threshold() == 0.5
    assert pipe.named_steps["clf"].C == 0.01 and pipe.named_steps["clf"].class_weight == "balanced"
    assert set(core.GROUP_OF) == set(rec["features"]) == set(core.UNIT) == set(core.SOURCE)


@pytest.mark.parametrize("seed", range(25))
def test_demo_scores_match_frozen_pipeline(seed):
    h, b = _random_history(seed)
    X = core.features_from_history(h, b)
    p_demo = core.score(core.load_frozen(), X)
    p_ref = _independent_pipeline().predict_proba(X[core.frozen_record()["features"]])[:, 1][0]
    assert p_demo == p_ref
    _, s = core.explain(core.load_frozen(), X)       # manual re-trace equals predict_proba
    assert abs(s["score"] - p_ref) < 1e-10


def test_features_are_consistent_with_history():
    h, b = core.baseline_history()
    X = core.features_from_history(h, b).iloc[0]
    s = h[h.sleep_recorded]
    assert X.sleep_asleep_min_per_night == pytest.approx(s.asleep_min.mean())
    assert X.sleep_inbed_min_per_night >= X.sleep_asleep_min_per_night
    assert X.screen_min_daily_mean == pytest.approx(h.screen_min.mean())       # from window_stats
    assert X.screen_night_min_daily_mean <= X.screen_min_daily_mean
    assert X.coverage_sleep == pytest.approx(h.sleep_recorded.mean())
    assert core.coverage_ok(core.features_from_history(h, b))
    # no Fitbit days -> sleep/steps summaries and bout inputs are missing, and coverage fails
    h2 = h.assign(sleep_recorded=False, steps_recorded=False)
    X2 = core.features_from_history(h2, b)
    assert X2[["steps_daily_mean", "sedentary_bout_mean_min", "sleep_asleep_min_per_night"]].isna().all(axis=None)
    assert not core.coverage_ok(X2)


def test_constraints_enforced():
    h, b = core.baseline_history()
    h.loc[0, "night_screen_min"] = h.loc[0, "screen_min"] + 50
    h.loc[1, "steps"] = -5
    b["sedentary_bout_max_min"] = 5.0
    h2, b2, notes = core.clean_history(h, b)
    assert h2.loc[0, "night_screen_min"] == h2.loc[0, "screen_min"]
    assert h2.loc[1, "steps"] == 0
    assert b2["sedentary_bout_max_min"] >= b2["sedentary_bout_mean_min"]
    assert len(notes) == 3


def test_streamlit_app_runs_and_matches_pipeline():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    assert any("Educational research demo—not a diagnosis" in w.value for w in at.warning)
    metric = {m.label: m.value for m in at.metric}
    h, b = core.baseline_history()
    p = _independent_pipeline().predict_proba(core.features_from_history(h, b))[:, 1][0]
    assert metric["Original score"] == metric["Edited score"] == f"{p:.3f}"
    assert metric["Balanced accuracy"] == "0.550" and metric["Precision"] == "0.231" and metric["Recall"] == "0.382"
    # press a quick experiment and compare with the pipeline on the identical edited history
    next(x for x in at.button if x.label.startswith("Fewer steps")).click().run()
    h2 = h.copy(); h2["steps"] = (h2.steps * 0.4).round(-1)
    p2 = _independent_pipeline().predict_proba(core.features_from_history(h2, b))[:, 1][0]
    assert {m.label: m.value for m in at.metric}["Edited score"] == f"{p2:.3f}"
    pd.testing.assert_frame_equal(at.session_state["X_edited"], core.features_from_history(h2, b))


def test_ineligible_window_is_labelled_and_illustrative():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    next(x for x in at.button if x.label.startswith("Remove 8 Fitbit")).click().run()
    assert not at.exception
    assert any("Not eligible" in e.value and "illustrative only" in e.value for e in at.error)
    metric = {m.label: m.value for m in at.metric}
    assert "Edited score (illustrative only)" in metric
    assert metric["Predicted category (edited)"] == "Not eligible"


def test_contributions_sum_to_logit_change():
    """Manual coefficient x z contributions reproduce predict_proba, and their differences
    (what the chart shows, including any combined remainder) sum to the change in log-odds."""
    pipe = core.load_frozen()
    h, b = core.baseline_history()
    h2, b2 = _random_history(3)
    t0, s0 = core.explain(pipe, core.features_from_history(h, b))
    t1, s1 = core.explain(pipe, core.features_from_history(h2, b2))
    d = t1["contribution (coef x z)"] - t0["contribution (coef x z)"]
    assert abs(d.sum() - (s1["logit"] - s0["logit"])) < 1e-12


def test_demo_manifest_is_current():
    import subprocess
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "update_demo_manifest.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
