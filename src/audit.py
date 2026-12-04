"""Step 1 - Data audit (aggregate outputs only).

Run:  .venv/bin/python src/audit.py

Writes reports/data_audit.md and aggregate tables in reports/tables/.
Nothing participant-level (IDs, individual rows) is written to reports/.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from common import (feature_path, load_config, read_csv_cols, read_header, read_small_csv, save_json,
                    split_col, year_dir)

warnings.filterwarnings("ignore", category=RuntimeWarning)
YEARS = ["INS-W_1", "INS-W_2", "INS-W_3", "INS-W_4"]
MODALITIES = ["bluetooth", "call", "location", "rapids", "screen", "sleep", "steps", "wifi"]

# Pairs used to verify what "14dhist" means: (daily allday column, 14dhist column, aggregation)
WINDOW_TESTS = {
    "steps": [("f_steps:fitbit_steps_summary_rapids_maxsumsteps:allday",
               "f_steps:fitbit_steps_summary_rapids_avgsumsteps:14dhist", "mean"),
              ("f_steps:fitbit_steps_summary_rapids_maxsumsteps:allday",
               "f_steps:fitbit_steps_summary_rapids_maxsumsteps:14dhist", "max")],
    "screen": [("f_screen:phone_screen_rapids_sumdurationunlock:allday",
                "f_screen:phone_screen_rapids_sumdurationunlock:14dhist", "sum"),
               ("f_screen:phone_screen_rapids_countepisodeunlock:allday",
                "f_screen:phone_screen_rapids_countepisodeunlock:14dhist", "sum")],
    "sleep": [("f_slp:fitbit_sleep_summary_rapids_sumdurationasleepmain:allday",
               "f_slp:fitbit_sleep_summary_rapids_sumdurationasleepmain:14dhist", "sum"),
              ("f_slp:fitbit_sleep_summary_rapids_countepisodemain:allday",
               "f_slp:fitbit_sleep_summary_rapids_countepisodemain:14dhist", "sum")],
}
NORM_TESTS = {
    "steps": "f_steps:fitbit_steps_summary_rapids_maxsumsteps{v}:allday",
    "screen": "f_screen:phone_screen_rapids_sumdurationunlock{v}:allday",
    "sleep": "f_slp:fitbit_sleep_summary_rapids_sumdurationasleepmain{v}:allday",
}
WINDOWS = {"[t-13, t]": (13, 0), "[t-14, t-1]": (14, 1), "[t-14, t]": (14, 0), "[t-12, t]": (12, 0)}


def window_agg(x: pd.Series, lo: int, hi: int, how: str) -> pd.Series:
    stacked = pd.concat([x.shift(k) for k in range(hi, lo + 1)], axis=1)
    if how == "sum":
        return stacked.sum(axis=1, min_count=1)
    return getattr(stacked, how)(axis=1)


def verify_windows(cfg, mod: str) -> list[dict]:
    rows = []
    for daily, hist, how in WINDOW_TESTS[mod]:
        df = read_csv_cols(feature_path(cfg, mod), ["pid", "date", daily, hist])
        for wname, (lo, hi) in WINDOWS.items():
            hits = []
            for _, d in df.groupby("pid"):
                d = d.set_index("date").sort_index()
                d = d.reindex(pd.date_range(d.index.min(), d.index.max()))
                est = window_agg(d[daily], lo, hi, how)
                ok = d[hist].notna() & est.notna()
                hits.append(np.isclose(est[ok], d[hist][ok], rtol=1e-6, atol=1e-6))
            h = np.concatenate(hits)
            rows.append({"modality": mod, "hist_feature": hist.split(":")[1], "agg": how,
                         "candidate_window": wname, "match_rate": round(h.mean(), 4), "n_rows": len(h)})
    return rows


def verify_norm(cfg, mod: str) -> dict:
    raw, nrm = NORM_TESTS[mod].format(v=""), NORM_TESTS[mod].format(v="_norm")
    df = read_csv_cols(feature_path(cfg, mod), ["pid", "date", raw, nrm]).sort_values(["pid", "date"])
    full, past = [], []
    for _, d in df.groupby("pid"):
        x, y = d[raw], d[nrm]
        q = x.quantile(.95) - x.quantile(.05)
        ok = x.notna() & y.notna()
        if q > 0 and ok.any():
            full.append(np.isclose(((x - x.median()) / q)[ok], y[ok], atol=1e-4))
            eq = x.expanding().quantile(.95) - x.expanding().quantile(.05)
            m = ok & (eq > 0)
            past.append(np.isclose(((x - x.expanding().median()) / eq)[m], y[m], atol=1e-4))
    return {"modality": mod, "feature": raw.split(":")[1],
            "match_whole_period_per_participant": round(np.concatenate(full).mean(), 4),
            "match_past_only_expanding": round(np.concatenate(past).mean(), 4)}


def verify_screen_aggregation(cfg) -> pd.DataFrame:
    """Why screen 14dhist values differ from window-aggregated daily values.

    Compares the provided 14dhist value with the same statistic recomputed from daily
    `allday` values over [t-13, t]. If 14dhist were built from daily values, ratios would be 1.
    """
    P = "f_screen:phone_screen_rapids_"
    tests = [("sumdurationunlock", "sum"), ("countepisodeunlock", "sum"), ("maxdurationunlock", "max")]
    cols = ["pid", "date"] + [f"{P}{f}:{s}" for f, _ in tests for s in ("allday", "14dhist")]
    df = read_csv_cols(feature_path(cfg, "screen"), cols)
    parts = []
    for _, d in df.groupby("pid"):
        d = d.set_index("date").sort_index()
        d = d.reindex(pd.date_range(d.index.min(), d.index.max()))
        for f, how in tests:
            x, y = d[f"{P}{f}:allday"], d[f"{P}{f}:14dhist"]
            est = window_agg(x, 13, 0, how)
            full = x.notna().rolling(14, min_periods=1).sum() >= 14
            ok = y.notna() & est.notna()
            parts.append(pd.DataFrame({"feature": f, "y": y[ok], "est": est[ok], "full": full[ok]}))
    r = pd.concat(parts, ignore_index=True)
    r["match"] = np.isclose(r.y, r.est, rtol=1e-6, atol=1e-6)
    r["ratio"] = r.y / r.est.replace(0, np.nan)
    r["match_full"] = r.match.where(r.full)
    r["match_partial"] = r.match.where(~r.full)
    out = r.groupby("feature").agg(
        n=("match", "size"), match_rate=("match", "mean"),
        match_rate_all_14_days_observed=("match_full", "mean"),
        match_rate_some_days_missing=("match_partial", "mean"),
        ratio_median=("ratio", "median"), ratio_p05=("ratio", lambda v: v.quantile(.05)),
        ratio_p95=("ratio", lambda v: v.quantile(.95)),
        share_provided_greater=("ratio", lambda v: (v > 1 + 1e-6).mean()),
        share_provided_smaller=("ratio", lambda v: (v < 1 - 1e-6).mean())).round(4).reset_index()
    return out


def verify_rapids_duplication(cfg) -> list[dict]:
    rap_cols = set(read_header(feature_path(cfg, "rapids")))
    out = []
    union = set()
    for mod in ["bluetooth", "call", "location", "screen", "sleep", "steps", "wifi"]:
        cols = [c for c in read_header(feature_path(cfg, mod)) if split_col(c)]
        union |= set(cols)
        # value check on the 14dhist raw columns of the modality
        check = [c for c in cols if c.endswith(":14dhist") and split_col(c)[2] == ""][:25]
        a = read_csv_cols(feature_path(cfg, mod), ["pid", "date"] + check)
        b = read_csv_cols(feature_path(cfg, "rapids"), ["pid", "date"] + check)
        m = a.merge(b, on=["pid", "date"], suffixes=("_m", "_r"), validate="one_to_one")
        eq = np.mean([np.allclose(m[c + "_m"], m[c + "_r"], equal_nan=True) for c in check])
        out.append({"modality": mod, "n_feature_cols": len(cols),
                    "share_cols_in_rapids": round(np.mean([c in rap_cols for c in cols]), 4),
                    "rows_matched": len(m), "rows_modality": len(a),
                    "share_checked_cols_identical": round(eq, 4)})
    rap_feat = {c for c in rap_cols if split_col(c)}
    out.append({"modality": "rapids_only (not in any modality file)",
                "n_feature_cols": len(rap_feat - union)})
    return out


def file_inventory(cfg) -> pd.DataFrame:
    rows = []
    for y in YEARS:
        base = year_dir(cfg, y)
        for p in sorted(base.glob("*/*.csv")):
            if p.parent.name == "FeatureData":
                hdr = read_header(p)
                df = pd.read_csv(p, usecols=["pid", "date"])
                n_feat = sum(1 for c in hdr if split_col(c))
            else:
                df = read_small_csv(p)
                n_feat = df.shape[1] - 2
            r = {"year": y, "folder": p.parent.name, "file": p.name, "rows": len(df),
                 "n_feature_or_survey_cols": n_feat, "n_participants": df["pid"].nunique()}
            if "date" in df:
                dt = pd.to_datetime(df["date"])
                r.update(date_min=dt.min().date(), date_max=dt.max().date(),
                         dup_pid_date=int(df.duplicated(["pid", "date"]).sum()))
            rows.append(r)
    return pd.DataFrame(rows)


def column_catalog(cfg) -> pd.DataFrame:
    rows = []
    for mod in ["screen", "sleep", "steps"]:
        for c in read_header(feature_path(cfg, mod)):
            s = split_col(c)
            if s:
                rows.append({"modality": mod, "version": s[2] or "raw", "segment": s[3]})
    return (pd.DataFrame(rows).groupby(["modality", "version", "segment"]).size()
            .rename("n_columns").reset_index())


def label_audit(cfg) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summ, subscale_rows, wd_rows = [], [], []
    for y in YEARS:
        d = read_small_csv(year_dir(cfg, y) / "SurveyData" / "dep_weekly.csv")
        d["date"] = pd.to_datetime(d["date"])
        has_phq = d["phq4"].notna() if "phq4" in d else pd.Series(False, index=d.index)
        sub = d["dep_weekly_subscale"].map({True: 1, False: 0, "True": 1, "False": 0})
        dup = d[d.duplicated(["pid", "date"], keep=False)]
        conflict = dup.groupby(["pid", "date"])["dep_weekly_subscale"].nunique(dropna=False).gt(1).sum()
        ema = d[has_phq | ("feel_depressed" in d and d.get("feel_depressed").notna())]
        summ.append({
            "year": y, "rows": len(d), "participants": d.pid.nunique(),
            "rows_with_phq4_total": int(has_phq.sum()),
            "rows_with_BDI2_only (end-term)": int((d["BDI2"].notna() & ~has_phq).sum()),
            "dep_equals_phq4_gt2_share": (round(((d.phq4[has_phq] > 2) == d.dep[has_phq]).mean(), 4)
                                          if has_phq.any() else None),
            "subscale_nonmissing": int(sub.notna().sum()),
            "subscale_prevalence": round(sub.mean(), 4),
            "dep_prevalence_weekly_rows": round(d.loc[has_phq, "dep"].mean(), 4) if has_phq.any() else None,
            "dup_pid_date_pairs": int(d.duplicated(["pid", "date"]).sum()),
            "dup_pairs_with_conflicting_subscale": int(conflict),
            "weekly_labels_per_participant_median": float(ema.groupby("pid").size().median()),
        })
        if has_phq.any():
            t = pd.DataFrame({"phq4_total": d.phq4, "sub": sub})[has_phq & sub.notna()]
            for k, g in t.groupby("phq4_total"):
                subscale_rows.append({"year": y, "phq4_total": int(k), "n": len(g),
                                      "share_depression_subscale_positive": round(g["sub"].mean(), 4)})
        for k, v in d.loc[sub.notna(), "date"].dt.day_name().value_counts().items():
            wd_rows.append({"year": y, "weekday": k, "n_labels": int(v)})
    return pd.DataFrame(summ), pd.DataFrame(subscale_rows), pd.DataFrame(wd_rows)


def cross_year_overlap(cfg) -> pd.DataFrame:
    pids = {y: set(read_small_csv(year_dir(cfg, y) / "ParticipantsInfoData" / "platform.csv"
                               )["pid"]) for y in YEARS}
    rows = []
    for i, a in enumerate(YEARS):
        for b in YEARS[i + 1:]:
            rows.append({"year_a": a, "year_b": b, "shared_pid_strings": len(pids[a] & pids[b])})
    return pd.DataFrame(rows)


def missingness_and_zeros(cfg) -> pd.DataFrame:
    rows = []
    for mod in ["screen", "sleep", "steps"]:
        hdr = read_header(feature_path(cfg, mod))
        cols = [c for c in hdr if split_col(c) and split_col(c)[2] == ""
                and split_col(c)[3] in ("allday", "14dhist")]
        df = pd.read_csv(feature_path(cfg, mod), usecols=cols)
        for seg in ("allday", "14dhist"):
            sc = [c for c in cols if c.endswith(":" + seg)]
            rows.append({"modality": mod, "segment": seg, "n_cols": len(sc),
                         "median_missing_share": round(df[sc].isna().mean().median(), 4),
                         "min_missing_share": round(df[sc].isna().mean().min(), 4),
                         "median_exact_zero_share_of_nonmissing":
                             round((df[sc] == 0).sum().div(df[sc].notna().sum()).median(), 4),
                         "n_cols_with_inf": int(np.isinf(df[sc].to_numpy(dtype=float)).any(axis=0).sum())})
    return pd.DataFrame(rows)


def main():
    cfg = load_config(writes="audit")
    T = cfg["reports_dir"] / "tables"
    print("inventory ...")
    inv = file_inventory(cfg); inv.to_csv(T / "audit_file_inventory.csv", index=False)
    cat = column_catalog(cfg); cat.to_csv(T / "audit_column_catalog.csv", index=False)
    print("labels ...")
    lab, subt, wd = label_audit(cfg)
    lab.to_csv(T / "audit_labels_by_year.csv", index=False)
    subt.to_csv(T / "audit_subscale_vs_phq4_total.csv", index=False)
    wd.to_csv(T / "audit_label_weekdays.csv", index=False)
    print("windows ...")
    win = pd.DataFrame([r for m in WINDOW_TESTS for r in verify_windows(cfg, m)])
    win.to_csv(T / "audit_14dhist_window_check.csv", index=False)
    print("norm ...")
    nrm = pd.DataFrame([verify_norm(cfg, m) for m in NORM_TESTS])
    nrm.to_csv(T / "audit_norm_leakage_check.csv", index=False)
    print("screen ...")
    scr = verify_screen_aggregation(cfg)
    scr.to_csv(T / "audit_screen_14dhist_check.csv", index=False)
    print("rapids ...")
    rap = pd.DataFrame(verify_rapids_duplication(cfg))
    rap.to_csv(T / "audit_rapids_duplication.csv", index=False)
    ov = cross_year_overlap(cfg); ov.to_csv(T / "audit_cross_year_pid_overlap.csv", index=False)
    print("missingness ...")
    miss = missingness_and_zeros(cfg); miss.to_csv(T / "audit_missingness.csv", index=False)
    plat = read_small_csv(year_dir(cfg) / "ParticipantsInfoData" / "platform.csv")
    plat_counts = plat["platform"].value_counts().to_dict()

    md = ["# Data audit (aggregate)", "",
          "Generated by `src/audit.py`. Aggregate counts only; no participant identifiers.", "",
          "## File inventory", inv.to_markdown(index=False), "",
          "## Feature column catalog (Year 2; sleep, steps, screen)", cat.to_markdown(index=False), "",
          "## Weekly depression labels", lab.to_markdown(index=False), "",
          "### Depression subscale positive rate by PHQ-4 total", subt.to_markdown(index=False), "",
          "### Label weekday distribution", wd.to_markdown(index=False), "",
          "## What `14dhist` covers (match rate of recomputed window vs provided column)",
          win.to_markdown(index=False), "",
          "## Are `_norm` features computed from each participant's whole study period?",
          nrm.to_markdown(index=False), "",
          "## Screen 14dhist vs. daily values (why screen summaries are excluded from the primary set)",
          "Provided 14dhist value vs. the same statistic recomputed from daily allday values over [t-13, t]. "
          "Counts and totals are never larger than the daily sums, and the longest session is often "
          "longer than any single day's. That partly fits summaries computed from raw sessions across the "
          "window (a session crossing midnight is not split), but the longest session is also sometimes "
          "shorter than a daily maximum, which merging cannot explain. Missing days do not explain the "
          "mismatch (total time and longest session match equally often with or without missing days; "
          "unlock counts match even less often when all 14 days are observed). The window-edge handling (e.g. a session running from the cutoff day "
          "into the survey day) is not documented and cannot be verified from the released features. "
          "This is an inference from the data.",
          scr.to_markdown(index=False), "",
          "## Does rapids.csv duplicate the per-modality files?", rap.to_markdown(index=False), "",
          "## Participant-ID strings shared across years", ov.to_markdown(index=False), "",
          "## Missingness and zeros (Year 2, raw features)", miss.to_markdown(index=False), "",
          f"## Platform (Year 2)\n{plat_counts}", ""]
    (cfg["reports_dir"] / "data_audit.md").write_text("\n".join(md))
    save_json({"platform_counts_year2": plat_counts}, cfg["reports_dir"] / "tables" / "audit_platform.json")
    print("done -> reports/data_audit.md")


if __name__ == "__main__":
    main()
