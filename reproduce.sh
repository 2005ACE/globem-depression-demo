#!/usr/bin/env bash
# REPRODUCE the documented experiments into reproduction/ (git-ignored) and compare every
# aggregate table with the committed record in reports/. Never writes to reports/ or outputs/.
# Needs the credentialed GLOBEM data (data_root in config.reproduce.yaml or $GLOBEM_DATA_ROOT).
# Runtime on an 8 GB laptop: roughly 15-25 minutes (the audit reads all four years).
#
#   ./reproduce.sh                 # refuses if reproduction/ already exists
#   REPRO_FORCE=1 ./reproduce.sh   # deletes reproduction/ first
#   PY=/path/to/python ./reproduce.sh
#
# Note: step "cross_year_eval.py reproduce" refits the FROZEN specification (no tuning) and
# re-scores Year 4 inside reproduction/ only, to check that the reported result is reproduced.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$(pwd)
PY=${PY:-$ROOT/.venv/bin/python}
export GLOBEM_CONFIG=${GLOBEM_CONFIG:-$ROOT/config.reproduce.yaml}
export PYTHONWARNINGS=ignore
if [ -d reproduction ]; then
  if [ "${REPRO_FORCE:-0}" = 1 ]; then rm -rf reproduction; else
    echo "reproduction/ exists; delete it or run with REPRO_FORCE=1"; exit 1; fi
fi
"$PY" -m pytest -q tests
cd src
"$PY" -W ignore audit.py
"$PY" -W ignore audit_location.py
"$PY" -W ignore build_dataset.py
"$PY" -W ignore split.py
for fs in v1_all_features v2_primary; do
  for t in y_dep_subscale y_phq4_total; do
    "$PY" -W ignore train.py --target $t --feature-set $fs
    "$PY" -W ignore evaluate.py --target $t --feature-set $fs
  done
done
"$PY" -W ignore cv_compare.py                       # location comparison (training participants)
"$PY" -W ignore cross_year_eval.py reproduce        # frozen spec refit + Year 4 re-score, compared
"$PY" -W ignore temporal_features.py
"$PY" -W ignore diagnose.py
"$PY" -W ignore improve_compare.py --screening pre_split   # original (superseded) improvement run
"$PY" -W ignore improve_compare.py --screening in_fold     # corrected improvement run
cd "$ROOT"
"$PY" tools/compare_reproduction.py
