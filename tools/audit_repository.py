"""Pre-publication audit of the git repository: current tree AND every blob in history.

    .venv/bin/python tools/audit_repository.py

Prints counts and file names only, never participant IDs or secret values. Participant IDs
are read from the local GLOBEM copy (if available) and held in memory only.
Checks: participant IDs and ID-shaped tokens, identifier/date columns and large tables,
data/model file types, large blobs, credentials, e-mail addresses, home-directory paths,
notebook outputs. Exit code 1 if anything is flagged.
"""
from __future__ import annotations

import io
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def git(*a) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, check=True).stdout


def participant_ids() -> set[str]:
    try:
        from common import load_config
        root = Path(load_config()["data_root"])
    except Exception:
        return set()
    ids = set()
    for y in ["INS-W_1", "INS-W_2", "INS-W_3", "INS-W_4"]:
        for p in (root / y / "SurveyData").glob("*.csv"):
            ids |= set(pd.read_csv(p, usecols=["pid"])["pid"].astype(str))
        plat = root / y / "ParticipantsInfoData" / "platform.csv"
        if plat.exists():
            ids |= set(pd.read_csv(plat, usecols=["pid"])["pid"].astype(str))
    return ids


SECRET = {"private key": r"-----BEGIN [A-Z ]*PRIVATE KEY", "aws key": r"AKIA[0-9A-Z]{16}",
          "github token": r"gh[pousr]_[A-Za-z0-9]{30,}", "openai/anthropic key": r"sk-[A-Za-z0-9_-]{20,}",
          "secret assignment": r"(?i)(api[_-]?key|secret|password|passwd|token)\s*[:=]\s*['\"][^'\"]{8,}"}
EMAIL = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}"
ALLOWED_EMAILS = {"noreply@anthropic.com"}            # commit-trailer address only
HOME = r"/(Users|home)/[A-Za-z0-9_.-]+"
DATA_EXT = (".parquet", ".pkl", ".joblib", ".npy", ".npz", ".h5", ".zip", ".gz", ".pdf", ".xlsx", ".db", ".sqlite")
# PDFs we generate ourselves: figures made from aggregate results, and the report itself
ALLOWED_PDF = re.compile(r"(^|/)(figures|figures_final)/[^/]+\.pdf$|(^|/)acl_report\.pdf$")
# The single fitted model whose publication is permitted (primary frozen pipeline, hash-checked).
# Exempt only from the file-TYPE rule; its bytes are still scanned for IDs, e-mails, paths, secrets.
ALLOWED_MODEL = "outputs/frozen/y_dep_subscale__logistic_regression.joblib"
ID_COLS = {"pid", "participant", "participant_id", "date", "survey_date", "cutoff_date", "example_id"}


def scan(blobs: dict[str, bytes], ids: set[str], label: str) -> int:
    shapes = {re.sub(r"[0-9]", "9", re.sub(r"[a-zA-Z]", "a", p)) for p in ids}
    shape_re = [re.compile(r"\b" + re.escape(s).replace("a", "[a-zA-Z]").replace("9", "[0-9]") + r"\b") for s in shapes]
    flags = []
    for name, b in blobs.items():
        base0 = name.split(" (blob")[0]
        if base0.endswith(DATA_EXT) and not ALLOWED_PDF.search(base0) and base0 != ALLOWED_MODEL:
            flags.append((name, "data/model file type"))
        if len(b) > 2_000_000:
            flags.append((name, f"large blob {len(b) / 1e6:.1f} MB"))
        base = name.split(" (blob")[0]
        if base.endswith(".png"):
            continue
        t = b.decode("utf-8", "ignore")
        if ids and any(p in t for p in ids):
            flags.append((name, "contains a participant ID"))
        elif any(r.search(t) for r in shape_re):
            flags.append((name, "token shaped like a participant ID"))
        for k, rx in SECRET.items():
            if re.search(rx, t):
                flags.append((name, k))
        if set(re.findall(EMAIL, t)) - ALLOWED_EMAILS:
            flags.append((name, "e-mail address"))
        if re.search(HOME, t):
            flags.append((name, "home-directory path"))
        if base.endswith(".csv"):
            try:
                d = pd.read_csv(io.BytesIO(b))
                bad = sorted(ID_COLS & {c.lower() for c in d.columns})
                if bad:
                    flags.append((name, f"identifier/date columns {bad}"))
                if len(d) > 500:
                    flags.append((name, f"{len(d)} rows (row-level data?)"))
            except Exception:
                flags.append((name, "unparseable CSV"))
        if base.endswith(".ipynb"):
            nb = json.loads(t)
            outs = [o for c in nb.get("cells", []) for o in c.get("outputs", [])]
            if any(o.get("output_type") == "error" or o.get("name") == "stderr" for o in outs):
                flags.append((name, "notebook error/stderr output"))
    print(f"[{label}] files scanned: {len(blobs)}; flagged: {len(flags)}")
    for f in sorted(set(flags)):
        print("   ", *f)
    return len(set(flags))


def main():
    ids = participant_ids()
    print(f"participant IDs loaded for matching: {len(ids)} (values not shown)")
    # the index = what the next commit will contain (stage your changes first)
    tree = {f: git("show", f":{f}") for f in git("ls-files", "-z").decode().split("\0") if f}
    n = scan(tree, ids, "staged tree (index)")
    objs = [l.split(" ", 1) for l in git("rev-list", "--all", "--objects").decode().splitlines() if " " in l]
    hist = {}
    for sha, path in objs:
        if git("cat-file", "-t", sha).strip() == b"blob":
            hist[f"{path} (blob {sha[:8]})"] = git("cat-file", "-p", sha)
    n += scan(hist, ids, "all committed history")
    commits = git("log", "--all", "--format=%H").decode().split()
    authors = set(git("log", "--all", "--format=%ae%n%ce").decode().split())
    print(f"commits: {len(commits)}; distinct author/committer e-mail addresses in metadata: {len(authors)} "
          "(published with the history if pushed; not shown here)")
    sys.exit(1 if n else 0)


if __name__ == "__main__":
    main()
