"""Shared helpers: configuration, paths, and column-name conventions.

GLOBEM feature columns follow `[type]:[feature_name][version]:[time_segment]`, e.g.
`f_steps:fitbit_steps_summary_rapids_avgsumsteps:14dhist`. `version` is empty (raw),
`_norm`, or `_dis`. We never use `_norm`/`_dis` because they were computed with each
participant's whole-study statistics (verified in audit.py), which includes future days.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


ORIGINAL_OUTPUTS = PROJECT_ROOT / "outputs"
ORIGINAL_REPORTS = PROJECT_ROOT / "reports"
# The committed evaluation record. While it exists, scripts that write results refuse to run
# in "original" mode unless GLOBEM_ALLOW_OVERWRITE=1 (see README, "Reproduce vs. develop").
ORIGINAL_RECORD = ORIGINAL_REPORTS / "runs" / "cross_year" / "cross_year_results.csv"
MODES = ("original", "reproduce", "develop", "smoke")


def _resolve(p) -> Path:
    p = Path(p).expanduser()
    return (p if p.is_absolute() else PROJECT_ROOT / p).resolve()


def load_config(path: str | Path | None = None, writes: str | None = None) -> dict:
    """Load the experiment configuration.

    path:   explicit config file; else $GLOBEM_CONFIG; else config.yaml (the original record).
    writes: name of the calling script if it writes results. In "original" mode such scripts
            refuse to run while the committed evaluation record exists, unless
            GLOBEM_ALLOW_OVERWRITE=1 is set, so the original results are never overwritten silently.
    Environment override: GLOBEM_DATA_ROOT replaces `data_root` (dataset location).
    """
    path = Path(path) if path else Path(os.environ.get("GLOBEM_CONFIG", PROJECT_ROOT / "config.yaml"))
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["config_path"] = str(path)
    cfg["mode"] = cfg.get("mode", "original")
    assert cfg["mode"] in MODES, f"unknown mode {cfg['mode']}"
    cfg["data_root"] = str(Path(os.environ.get("GLOBEM_DATA_ROOT", cfg["data_root"])).expanduser())
    cfg["outputs_dir"] = _resolve(cfg["outputs_dir"])
    cfg["reports_dir"] = _resolve(cfg["reports_dir"])
    if cfg["mode"] != "original":
        if {cfg["outputs_dir"], cfg["reports_dir"]} & {ORIGINAL_OUTPUTS.resolve(), ORIGINAL_REPORTS.resolve()}:
            raise SystemExit(f"{path}: mode '{cfg['mode']}' must not write to the original outputs/ or reports/")
    elif writes and ORIGINAL_RECORD.exists() and os.environ.get("GLOBEM_ALLOW_OVERWRITE") != "1":
        raise SystemExit(
            f"{writes}: refusing to write into the original results (reports/, outputs/).\n"
            "  To reproduce:   GLOBEM_CONFIG=config.reproduce.yaml ./reproduce.sh  (writes to reproduction/)\n"
            "  To deliberately regenerate the original record: set GLOBEM_ALLOW_OVERWRITE=1 "
            "(changes then show up in `git diff`).")
    for sub in ["tables"]:
        (cfg["reports_dir"] / sub).mkdir(parents=True, exist_ok=True)
    cfg["outputs_dir"].mkdir(parents=True, exist_ok=True)
    return cfg


def run_dirs(cfg: dict, feature_set: str) -> dict[str, Path]:
    """Per-feature-set result folders: aggregate reports (committable) and local models."""
    base = cfg["reports_dir"] / "runs" / feature_set
    d = {"tables": base / "tables", "figures": base / "figures",
         "models": cfg["outputs_dir"] / "models" / feature_set}
    for p in d.values():
        p.mkdir(parents=True, exist_ok=True)
    return d


def year_dir(cfg: dict, year: str | None = None) -> Path:
    return Path(cfg["data_root"]) / (year or cfg["year"])


def feature_path(cfg: dict, modality: str, year: str | None = None) -> Path:
    return year_dir(cfg, year) / "FeatureData" / f"{modality}.csv"


def read_header(path: Path) -> list[str]:
    with open(path) as f:
        return f.readline().rstrip("\n").split(",")


def read_csv_cols(path: Path, cols: list[str]) -> pd.DataFrame:
    """Read only the requested columns (files are large) and parse dates."""
    df = pd.read_csv(path, usecols=cols)
    df["date"] = pd.to_datetime(df["date"])
    return df


def read_small_csv(path: Path) -> pd.DataFrame:
    """Survey/participant files: some have a leading unnamed index column, some do not."""
    df = pd.read_csv(path)
    return df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])


def split_col(col: str) -> tuple[str, str, str, str] | None:
    """Return (type, base_name, version, segment) or None for non-feature columns."""
    parts = col.split(":")
    if len(parts) != 3:
        return None
    ftype, name, seg = parts
    version = ""
    for v in ("_norm", "_dis"):
        if name.endswith(v):
            name, version = name[: -len(v)], v
    return ftype, name, version, seg


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
