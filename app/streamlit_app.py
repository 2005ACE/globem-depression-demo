"""Educational Streamlit demo of the FROZEN primary model (Years 2-3 -> Year 4).

    .venv/bin/streamlit run app/streamlit_app.py

Uses synthetic inputs and saved aggregate results only; never opens participant data. Runs
locally or on Streamlit Community Cloud (hosted copy: https://globem-depression-demo.streamlit.app).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_core as core  # noqa: E402

st.set_page_config(page_title="GLOBEM model demo", page_icon="📊", layout="wide")

BLUE, GRAY, ORANGE = "#2563eb", "#9ca3af", "#d97706"
BANNER = "Educational research demo—not a diagnosis or a tool for making health decisions."


# ---------------------------------------------------------------- loading (cached, read-only)
@st.cache_resource
def load():
    hashes = core.verify_hashes()
    return core.load_frozen(), core.frozen_record(), hashes


try:
    PIPE, REC, HASHES = load()
except (FileNotFoundError, RuntimeError) as e:
    st.error(str(e))
    st.stop()
THR = core.threshold()
FEATS = core.features()


def category(p: float) -> str:
    return "Flagged: elevated" if p >= THR else "Not flagged"


# ---------------------------------------------------------------- session state
if "ver" not in st.session_state:
    h, b = core.baseline_history()
    st.session_state.update(ver=0, orig_hist=h, orig_bouts=b, base_hist=h.copy(), base_bouts=dict(b))


def set_base(h: pd.DataFrame, b: dict):
    st.session_state.base_hist, st.session_state.base_bouts = h, b
    st.session_state.ver += 1


# ---------------------------------------------------------------- header
st.warning(BANNER, icon="⚠️")
st.title("How the frozen depression-survey model makes a prediction")
st.caption("Primary model of the GLOBEM class project: logistic regression trained on Years 2–3, "
           "evaluated once on Year 4. Every value you edit here is **synthetic**; no participant data is loaded.")

tab1, tab2, tab3 = st.tabs(["① Explore a prediction", "② Understand the pipeline", "③ Understand the results"])

# =============================================================================================
# TAB 1
# =============================================================================================
with tab1:
    ver = st.session_state.ver
    base = st.session_state.base_hist
    day_label = base["day"].map(lambda d: f"Day {d}")

    st.subheader("A synthetic 14-day history")
    st.markdown(
        "The model sees the **14 days before a weekly survey** (Day −14 to Day −1; the survey day itself "
        "is never used). Edit any cell below, untick a day to make it *not recorded*, or try a quick "
        "experiment. From these days the demo rebuilds the model's 21 inputs in three ways: **11** window statistics "
        "come from the project's own feature code (`window_stats`); **7** are synthetic stand-ins for summaries that "
        "GLOBEM provides ready-made (re-created here from the same days); and **3** activity-bout summaries are "
        "entered directly in the Activity tab. The table further down labels which is which.")

    c1, c2, c3, c4, c5 = st.columns(5)

    sleep_tab, act_tab, phone_tab, cov_tab = st.tabs(["😴 Sleep", "🚶 Activity", "📱 Phone use", "🗓️ Coverage"])
    num = st.column_config.NumberColumn
    with sleep_tab:
        st.caption("One main sleep per night; values on an unticked (not recorded) night are ignored. In-bed time and efficiency are **derived** (in bed = asleep + "
                   "awake + time to fall asleep; efficiency = 100 × asleep ÷ in bed) so they stay consistent.")
        sleep = st.data_editor(
            base[["sleep_recorded", "asleep_min", "awake_min", "latency_min"]].assign(day=day_label)
            .set_index("day"), key=f"sleep_{ver}", width="stretch",
            column_config={"sleep_recorded": st.column_config.CheckboxColumn("Recorded?"),
                           "asleep_min": num("Asleep (min)", min_value=0, max_value=1080, step=1),
                           "awake_min": num("Awake in bed (min)", min_value=0, max_value=300, step=1),
                           "latency_min": num("Time to fall asleep (min)", min_value=0, max_value=120, step=1)})
    with act_tab:
        st.caption("Daily step count from the Fitbit. The three bout summaries come from minute-level data "
                   "that a daily table cannot reproduce, so they are entered directly for the whole window.")
        a1, a2 = st.columns([3, 2])
        with a1:
            act = st.data_editor(
                base[["steps_recorded", "steps"]].assign(day=day_label).set_index("day"),
                key=f"act_{ver}", width="stretch",
                column_config={"steps_recorded": st.column_config.CheckboxColumn("Recorded?"),
                               "steps": num("Steps", min_value=0, max_value=60000, step=10)})
        with a2:
            bb = st.session_state.base_bouts
            bouts = {
                "sedentary_bout_mean_min": st.number_input(
                    "Mean sedentary bout (min)", 1.0, 300.0, float(bb["sedentary_bout_mean_min"]), 1.0, key=f"b1_{ver}"),
                "sedentary_bout_max_min": st.number_input(
                    "Longest sedentary bout (min)", 1.0, 1440.0, float(bb["sedentary_bout_max_min"]), 10.0,
                    key=f"b2_{ver}", help="Must be ≥ the mean bout. Long values are normal: sleep counts as sedentary."),
                "active_bout_mean_min": st.number_input(
                    "Mean active bout (min)", 0.5, 60.0, float(bb["active_bout_mean_min"]), 0.5, key=f"b3_{ver}"),
            }
    with phone_tab:
        st.caption("Unlocked-screen minutes, number of unlocks, and screen minutes between 12 am and 6 am "
                   "(night minutes cannot exceed total minutes).")
        phone = st.data_editor(
            base[["phone_recorded", "screen_min", "unlocks", "night_screen_min"]].assign(day=day_label)
            .set_index("day"), key=f"phone_{ver}", width="stretch",
            column_config={"phone_recorded": st.column_config.CheckboxColumn("Recorded?"),
                           "screen_min": num("Screen (min)", min_value=0, max_value=1440, step=1),
                           "unlocks": num("Unlocks", min_value=0, max_value=1000, step=1),
                           "night_screen_min": num("Night screen (min)", min_value=0, max_value=360, step=1)})

    edited = base.copy()
    for part in (sleep, act, phone):
        for c in part.columns:
            edited[c] = part[c].to_numpy()
    edited, bouts, notes = core.clean_history(edited, bouts)

    # quick experiments (applied to the current edits)
    if c1.button("Shorter, irregular sleep", width="stretch"):
        h = edited.copy(); h["asleep_min"] = np.where(h.day % 2 == 0, 300, 510); set_base(h, bouts); st.rerun()
    if c2.button("Fewer steps (−60%)", width="stretch"):
        h = edited.copy(); h["steps"] = (h.steps * 0.4).round(-1); set_base(h, bouts); st.rerun()
    if c3.button("More unlocks (+80%)", width="stretch"):
        h = edited.copy(); h["unlocks"] = (h.unlocks * 1.8).round().clip(0, 1000); set_base(h, bouts); st.rerun()
    if c4.button("Remove 8 Fitbit days", width="stretch"):
        h = edited.copy(); m = h.day <= -7; h.loc[m, "sleep_recorded"] = False; h.loc[m, "steps_recorded"] = False
        set_base(h, bouts); st.rerun()
    if c5.button("↺ Reset to original", type="primary", width="stretch"):
        set_base(st.session_state.orig_hist.copy(), dict(st.session_state.orig_bouts)); st.rerun()

    for n in notes:
        st.info(f"Adjusted to keep inputs consistent: {n}.", icon="🔧")

    X0 = core.features_from_history(st.session_state.orig_hist, st.session_state.orig_bouts)
    X1 = core.features_from_history(edited, bouts)
    st.session_state["X_edited"] = X1
    p0, p1 = core.score(PIPE, X0), core.score(PIPE, X1)

    with cov_tab:
        cov = X1.iloc[0]
        cc = st.columns(3)
        for col, (lab, k) in zip(cc, [("Sleep nights recorded", "coverage_sleep"),
                                      ("Step days recorded", "coverage_steps"),
                                      ("Phone days recorded", "coverage_screen")]):
            col.metric(lab, f"{round(cov[k] * 14)}/14", help=f"`{k}` = {cov[k]:.3f}")
        st.markdown(f"**Coverage rule** (fixed before modelling): keep a survey only if ≥ 50% of the 14 days "
                    f"have Fitbit data (sleep *or* steps) **and** ≥ 50% have phone data. "
                    "Untick *Recorded?* in the other tabs to change coverage.")

    st.divider()
    st.subheader("The model's output")
    eligible = core.coverage_ok(X1)
    if not eligible:
        st.error("**Not eligible:** this edited window **fails the coverage rule**, so the real pipeline would have "
                 "dropped this survey and never scored it. The edited score below is **illustrative only** "
                 "(it shows the model's arithmetic) and has no predicted category.", icon="🚫")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Original score", f"{p0:.3f}", help="Starting synthetic example")
    m2.metric("Edited score" if eligible else "Edited score (illustrative only)", f"{p1:.3f}",
              delta=f"{p1 - p0:+.3f}", delta_color="off")
    m3.metric("Decision threshold", f"{THR:.1f}", help="Fixed when the pipeline was frozen; score ≥ 0.5 → flagged")
    m4.metric("Predicted category (edited)", category(p1) if eligible else "Not eligible",
              help="'Flagged: elevated' = the model predicts an elevated depression-subscale answer on the "
                   "weekly survey (GLOBEM's dep_weekly_subscale). It is a survey-response category, not a diagnosis.")
    st.caption(f"Original example: **{category(p0)}** · Edited example: "
               f"**{category(p1) if eligible else 'not eligible (fails the coverage rule)'}**")

    sc = pd.DataFrame({"example": ["Original", "Edited"], "score": [p0, p1]})
    bars = alt.Chart(sc).mark_bar(cornerRadiusEnd=4, size=30).encode(
        x=alt.X("score:Q", scale=alt.Scale(domain=[0, 1]), title="Model score (0–1)"),
        y=alt.Y("example:N", title=None, sort=["Original", "Edited"]),
        color=alt.Color("example:N", scale=alt.Scale(domain=["Original", "Edited"], range=[GRAY, BLUE]), legend=None),
        tooltip=["example", alt.Tooltip("score:Q", format=".3f")])
    labels = bars.mark_text(align="left", dx=6).encode(text=alt.Text("score:Q", format=".3f"), color=alt.value("#374151"))
    rule = alt.Chart(pd.DataFrame({"t": [THR]})).mark_rule(strokeDash=[5, 4], color=ORANGE, size=2).encode(x="t:Q")
    rule_lab = alt.Chart(pd.DataFrame({"t": [THR], "l": ["threshold 0.5"]})).mark_text(
        dy=-8, color=ORANGE, fontWeight="bold").encode(x="t:Q", y=alt.value(0), text="l:N")
    st.altair_chart((bars + labels + rule + rule_lab).properties(height=190), width="stretch")

    st.info(
        "**How to read this score.** It is the logistic-regression output for this input row, **not a calibrated "
        "clinical probability**: the model used balanced class weights and strong regularisation (C = 0.01), so "
        "scores bunch near 0.5 and do not equal the chance of elevated symptoms. **Changing an input does not "
        "show a causal effect** — it only shows how this fitted model's arithmetic responds. Sleeping more or "
        "walking more would not be expected to change anyone's survey answer because of this model.", icon="ℹ️")

    # what changed
    st.subheader("Every input the model receives")
    st.caption("All 21 inputs, in the frozen order. Nothing is fixed to a hidden default: each value comes from "
               "the history above or the three bout inputs. Empty = missing (the pipeline imputes it; see tab ②).")
    tbl = pd.DataFrame({"group": [core.GROUP_OF[f] for f in FEATS], "input": FEATS,
                        "unit": [core.UNIT[f] for f in FEATS],
                        "original": X0.iloc[0].to_numpy(), "edited": X1.iloc[0].to_numpy(),
                        "how it is computed": [core.SOURCE[f] for f in FEATS]})
    tbl["changed"] = ~np.isclose(tbl.original.fillna(-1e9), tbl.edited.fillna(-1e9))
    tbl = tbl[["group", "input", "unit", "original", "edited", "changed", "how it is computed"]]
    st.dataframe(tbl.style.format({"original": "{:.3f}", "edited": "{:.3f}"}, na_rep="missing")
                 .apply(lambda r: ["background-color: rgba(37,99,235,0.10)" if r.changed else ""] * len(r), axis=1),
                 width="stretch", hide_index=True, height=420)

    st.subheader("Which inputs moved the score")
    t0, _ = core.explain(PIPE, X0)
    t1, _ = core.explain(PIPE, X1)
    base_name = lambda n: n.replace("missing__", "")
    d = (t1["contribution (coef x z)"] - t0["contribution (coef x z)"]).groupby(t1["model column"].map(base_name)).sum()
    d = d[d.abs() > 1e-6].sort_values(key=abs, ascending=False)
    TOP = 10
    if len(d) > TOP:  # keep the chart readable; the rest is shown as one combined bar
        d = pd.concat([d.head(TOP), pd.Series({f"all other inputs ({len(d) - TOP}, combined)": d.iloc[TOP:].sum()})])
    if d.empty:
        st.caption("No change yet — edit the history or press a quick experiment above.")
    else:
        dd = d.rename("change").rename_axis("input").reset_index()
        dd["direction"] = np.where(dd.change > 0, "toward flagged", "away from flagged")
        ch = alt.Chart(dd).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("change:Q", title="Change in log-odds contribution (edited − original)"),
            y=alt.Y("input:N", sort=dd.input.tolist(), title=None, axis=alt.Axis(labelLimit=320)),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["toward flagged", "away from flagged"],
                                                           range=[ORANGE, BLUE]), legend=alt.Legend(orient="top", title=None)),
            tooltip=["input", alt.Tooltip("change:Q", format="+.4f"), "direction"])
        st.altair_chart(ch.properties(height=42 * len(dd) + 120), width="stretch")
        st.caption("Each bar = coefficient × (scaled edited value − scaled original value), including the input's "
                   "missing-value indicator. Up to 10 inputs are shown individually; any others are combined into one bar, so "
                   "all bars together add up to the change in log-odds. This describes the model, not the person.")

# =============================================================================================
# TAB 2
# =============================================================================================
with tab2:
    st.subheader("1 · Pairing a survey with the 14 days before it")
    hist = edited
    rows = []
    for _, r in hist.iterrows():
        for src, flag in [("Sleep", "sleep_recorded"), ("Steps", "steps_recorded"), ("Phone", "phone_recorded")]:
            rows.append({"day": int(r.day), "source": src, "status": "recorded" if r[flag] else "not recorded"})
    for src in ["Sleep", "Steps", "Phone"]:
        rows.append({"day": 0, "source": src, "status": "survey day (not used)"})
    tl = pd.DataFrame(rows)
    dom = ["recorded", "not recorded", "survey day (not used)"]
    grid = alt.Chart(tl).mark_rect(cornerRadius=3, stroke="white", strokeWidth=2).encode(
        x=alt.X("day:O", title="Day relative to the weekly survey (your edited example); cutoff = Day −1",
                axis=alt.Axis(labelAngle=0)),
        y=alt.Y("source:N", title=None, sort=["Sleep", "Steps", "Phone"]),
        color=alt.Color("status:N", scale=alt.Scale(domain=dom, range=[BLUE, "#e5e7eb", "#4b5563"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["day", "source", "status"])
    st.altair_chart(grid.properties(height=260), width="stretch")
    st.markdown(
        "* A survey has a **date but no time**, so behaviour on the survey day might come after the answer. "
        "The **cutoff** is therefore the day before (Day −1), and the window is **Day −14 to Day −1**.\n"
        "* GLOBEM's provided `14dhist` summaries are read **at the cutoff date** (they cover that day and the 13 "
        "before it). The project's own statistics (spread, trend, daily means, coverage) are computed over the "
        "same 14 days by `build_dataset.window_stats`, which asserts that no day on or after the survey is used.\n"
        "* GLOBEM's `_norm` versions are never used: they are normalised with each person's whole study period, "
        "which includes the future.")

    st.subheader("2 · The fitted pipeline (loaded from the frozen file, not refitted)")
    steps = PIPE.named_steps
    imp, scl, clf = steps["impute"], steps["scale"], steps["clf"]
    n_ind = len(imp.indicator_.features_) if imp.indicator_ is not None else 0
    kept = int(steps["drop_sparse_constant"].keep_.sum())
    cards = [
        ("1. inf → missing", "Any ±infinity becomes a missing value.", "No parameters."),
        ("2. Drop sparse/constant", f"Kept **{kept} of {len(FEATS)}** inputs.",
         "Rule learned on training data: drop a column if > 50% missing or constant."),
        ("3. Median imputation", f"Missing → training median; **+{n_ind} missing-value indicator** columns.",
         f"{kept + n_ind} columns leave this step."),
        ("4. Standard scaling", "z = (value − training mean) ÷ training SD.", f"Fitted on {kept + n_ind} columns."),
        ("5. Logistic regression", f"C = {clf.C}, class_weight = '{clf.class_weight}', L2 penalty.",
         f"Intercept {clf.intercept_[0]:+.4f}; score = sigmoid(intercept + Σ coef × z)."),
    ]
    cols = st.columns(5)
    for col, (t, a, b) in zip(cols, cards):
        with col.container(border=True):
            st.markdown(f"**{t}**")
            st.markdown(a)
            st.caption(b)
    st.markdown(f"Then: **score ≥ {THR}** → *flagged: elevated*; otherwise *not flagged*. "
                f"Trained on {sum(v['examples'] for v in REC['training_counts'].values()):,} survey-weeks from "
                f"Years 2–3 (aggregate counts from `frozen_pipeline.json`).")

    with st.expander("Missing values — what happens when a day or a whole modality is missing?"):
        st.markdown(
            "Missing sensor data is **never filled with zero** (zero steps is a real value). Inside the pipeline, "
            "each missing input is replaced by the **median of the training data**, and a separate 0/1 "
            "**missingness indicator** is added for inputs that were ever missing in training, so the model can "
            "learn whether *missing itself* carries information. Spread and trend need ≥ "
            f"{core.MIN_DAYS_FOR_SPREAD} recorded days; otherwise they are missing. "
            "Try *Remove 8 Fitbit days* in tab ①: coverage drops and the window fails the coverage rule.")
    with st.expander("Scaling — why standardise?"):
        st.markdown(
            "Steps are in the thousands, efficiency is near 94 and coverage is between 0 and 1. Standardising puts "
            "every column on the same scale (z = number of training SDs from the training mean), so one penalty "
            "strength applies fairly to all coefficients, and coefficient sizes become comparable.")
    with st.expander("Class weighting — why 'balanced'?"):
        prev = REC["models"][core.MODEL_KEY]["train_prevalence"]
        st.markdown(
            f"Only **{prev:.1%}** of training survey-weeks were positive. Without weighting, a model can score well "
            "on accuracy by almost never flagging. `class_weight='balanced'` weights each class by "
            f"n ÷ (2 × class count): positives ≈ **{1 / (2 * prev):.2f}**, negatives ≈ **{1 / (2 * (1 - prev)):.2f}**. "
            "This is why scores sit around 0.5 rather than around the 19% base rate — and another reason the score "
            "is not a calibrated probability.")
    with st.expander("Decision threshold — why 0.5?"):
        st.markdown(
            "0.5 is the default for a balanced-weight logistic regression and was **fixed before Year 4 was "
            "scored**. Tuning the threshold on Year 4 would leak test information. A lower threshold would flag more "
            "weeks (higher recall, more false alarms); a higher one the reverse.")

    st.subheader("3 · Your edited input, step by step")
    t, s = core.explain(PIPE, X1)
    st.markdown(f"Intercept **{s['intercept']:+.4f}** + sum of contributions **{s['logit'] - s['intercept']:+.4f}** "
                f"= log-odds **{s['logit']:+.4f}** → sigmoid → score **{s['score']:.4f}** "
                f"(identical to the pipeline's `predict_proba`, checked in code).")
    st.dataframe(t.style.format({c: "{:.4f}" for c in t.columns if c not in ("model column", "missing in input")},
                                na_rep="—"), width="stretch", hide_index=True, height=560)
    st.caption("Rows starting with `missing__` are the indicator columns added by the imputer (1 = that input was missing).")

    st.subheader("4 · All fitted coefficients")
    co = t[["model column", "coefficient"]].copy()
    co["sign"] = np.where(co.coefficient > 0, "higher → toward flagged", "higher → away from flagged")
    cc = alt.Chart(co).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("coefficient:Q", title="Coefficient (per training SD)"),
        y=alt.Y("model column:N", sort="-x", title=None),
        color=alt.Color("sign:N", scale=alt.Scale(range=[BLUE, ORANGE],
                                                  domain=["higher → away from flagged", "higher → toward flagged"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["model column", alt.Tooltip("coefficient:Q", format="+.4f")])
    st.altair_chart(cc.properties(height=1000), width="stretch")
    st.caption("Coefficients are small because C = 0.01 is strong regularisation. They show associations the model "
               "learned in Years 2–3, not causes; correlated inputs share weight, so single signs can mislead.")

    with st.expander("Frozen artifact check (SHA-256)"):
        st.dataframe(HASHES, width="stretch", hide_index=True)
        st.caption("Computed when the app starts; the app refuses to load a model whose hash differs from "
                   "`reports/runs/cross_year/frozen_pipeline.json`. The app never writes to these files. "
                   "This repository contains only the primary model file; the other three frozen models show as not included.")

# =============================================================================================
# TAB 3
# =============================================================================================
with tab3:
    R = core.results()
    lr = R[(R.target == core.TARGET) & (R.model == "logistic_regression")].iloc[0]
    dm = R[(R.target == core.TARGET) & (R.model == "dummy")].iloc[0]
    ci = lambda s: tuple(float(x) for x in re.findall(r"[-\d.]+", s))
    st.subheader("Year 4: the single frozen evaluation")
    st.caption(f"Read from `reports/runs/cross_year/cross_year_results.csv` (aggregate only). "
               f"{int(lr.examples):,} survey-weeks from {int(lr.participants)} Year 4 participants; "
               f"{lr.prevalence:.1%} were elevated. Brackets = 95% participant-bootstrap intervals.")
    k = st.columns(6)
    for col, (name, key) in zip(k, [("Balanced accuracy", "balanced_accuracy"), ("Precision", "precision"),
                                    ("Recall", "recall"), ("F1", "f1"), ("ROC-AUC", "roc_auc"),
                                    ("Average precision", "average_precision")]):
        lo, hi = ci(lr[f"{key}_95ci"])
        col.metric(name, f"{lr[key]:.3f}", help=f"95% CI [{lo:.3f}, {hi:.3f}]")
        col.caption(f"95% CI [{lo:.3f}, {hi:.3f}]")

    left, right = st.columns([1, 1])
    TN, FP, FN, TP = (int(lr[c]) for c in ["TN", "FP", "FN", "TP"])
    with left:
        st.markdown("**Confusion matrix (threshold 0.5)**")
        cm = pd.DataFrame({"actual": ["Not elevated", "Not elevated", "Elevated", "Elevated"],
                           "predicted": ["Not flagged", "Flagged", "Not flagged", "Flagged"],
                           "n": [TN, FP, FN, TP], "name": ["TN", "FP", "FN", "TP"]})
        cm["label"] = cm.name + " = " + cm.n.astype(str)
        base_cm = alt.Chart(cm).encode(x=alt.X("predicted:N", sort=["Not flagged", "Flagged"], title="Model prediction",
                                                     axis=alt.Axis(labelAngle=0)),
                                       y=alt.Y("actual:N", sort=["Not elevated", "Elevated"], title="Survey answer"))
        st.altair_chart((base_cm.mark_rect(cornerRadius=4, stroke="white", strokeWidth=3).encode(
            color=alt.Color("n:Q", scale=alt.Scale(scheme="blues"), legend=None), tooltip=["name", "n"])
            + base_cm.mark_text(fontSize=18, fontWeight="bold").encode(
                text="label:N", color=alt.condition("datum.n > 600", alt.value("white"), alt.value("#111827"))))
            .properties(height=300), width="stretch")
    with right:
        flagged, total = FP + TP, TN + FP + FN + TP
        st.markdown("**What that means in weeks**")
        st.markdown(
            f"* Out of **{total:,}** survey-weeks, the model flagged **{flagged}**.\n"
            f"* Of those {flagged} flags, **{TP}** were weeks with an elevated answer (precision "
            f"{TP / flagged:.3f}); **{FP}** were false alarms.\n"
            f"* Of the **{TP + FN}** elevated weeks, it caught **{TP}** (recall {TP / (TP + FN):.3f}) and missed **{FN}**.")
        wk = pd.DataFrame({"outcome": ["TP: flagged, elevated", "FP: flagged, not elevated",
                                       "FN: missed, elevated", "TN: not flagged, not elevated"],
                           "weeks": [TP, FP, FN, TN], "o": [0, 1, 2, 3]})
        st.altair_chart(alt.Chart(wk).mark_bar(height=34).encode(
            x=alt.X("sum(weeks):Q", title=f"All {total:,} weeks", stack="zero"),
            color=alt.Color("outcome:N", sort=wk.outcome.tolist(),
                            scale=alt.Scale(domain=wk.outcome.tolist(), range=[BLUE, ORANGE, "#fdba74", "#e5e7eb"]),
                            legend=alt.Legend(orient="bottom", columns=2, title=None, labelLimit=320)),
            order="o:Q", tooltip=["outcome", "weeks"]).properties(height=190), width="stretch")

    st.subheader("Compared with a dummy baseline")
    rows = []
    for name, r in [("Frozen model", lr), ("Dummy baseline", dm)]:
        lo, hi = ci(r["balanced_accuracy_95ci"])
        rows.append({"model": name, "ba": r.balanced_accuracy, "lo": lo, "hi": hi})
    bd = pd.DataFrame(rows)
    pts = alt.Chart(bd).encode(y=alt.Y("model:N", title=None, sort=bd.model.tolist(), axis=alt.Axis(labelLimit=200)))
    st.altair_chart((
        pts.mark_rule(size=3, color="#374151").encode(x=alt.X("lo:Q", scale=alt.Scale(domain=[0.45, 0.65]),
                                                              title="Balanced accuracy (95% CI)"), x2="hi:Q")
        + pts.mark_point(filled=True, size=160).encode(
            x="ba:Q", color=alt.Color("model:N", scale=alt.Scale(domain=["Frozen model", "Dummy baseline"], range=[BLUE, GRAY]), legend=None),
            tooltip=["model", alt.Tooltip("ba:Q", format=".3f"), alt.Tooltip("lo:Q", format=".3f"), alt.Tooltip("hi:Q", format=".3f")])
        + pts.mark_text(dy=-16).encode(x="ba:Q", text=alt.Text("ba:Q", format=".3f"))
        + alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(strokeDash=[4, 4], color=GRAY).encode(x="x:Q")
    ).properties(height=210), width="stretch")
    st.markdown(
        f"The **dummy baseline** gives every week the training base rate ({REC['models'][core.DUMMY_KEY]['train_prevalence']:.3f}), "
        f"which is below 0.5, so it **flags nothing**: TN = {int(dm.TN)}, FN = {int(dm.FN)}, recall 0, balanced "
        f"accuracy 0.500. The frozen model's balanced accuracy is **{lr.balanced_accuracy:.3f}**, and its 95% interval "
        f"[{ci(lr.balanced_accuracy_95ci)[0]:.3f}, {ci(lr.balanced_accuracy_95ci)[1]:.3f}] stays above 0.5 — a small "
        "but measurable signal. Precision is low: most flags are false alarms.")

    st.subheader("Limitation: returning students")
    st.warning(
        "Year 4 is a later cohort, but participants are not linked across years, so returning students could not be "
        "removed. The GLOBEM paper's overlap table implies **about 113 of 195 Year 4 participants (~58%)** also took "
        "part in Year 2 or Year 3 (our arithmetic from that table). Some Year 4 weeks may therefore come from people whose earlier "
        "weeks were in the Years 2–3 training data. Read this result as **cross-year performance on a later cohort "
        "with possible returning participants**, not as performance on entirely new people.", icon="🔁")
    st.caption("Year 4 was scored once with hashes checked. Other numbers in the project (Year 2 test, nested CV) "
               "come from different settings and should not be compared directly with these.")
