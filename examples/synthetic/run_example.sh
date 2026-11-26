#!/usr/bin/env bash
# Runs the iteration-1 gradient-boosting pipeline end to end on synthetic
# mensa data (fake numbers, CPU only). Works from the repo root or from any
# directory, and from an exported tree (examples/synthetic next to src/).
#
# Usage: bash examples/synthetic/run_example.sh
# Environment: PYTHON=<interpreter> overrides python3 (default: python3).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
WORK="$HERE/work"
CONV="$ROOT/src/data-processing/mensa"
GB="$ROOT/src/gradient-boosting"
ITER=1
MODEL_DIR="$WORK/models/iter$ITER"

if ! "$PYTHON" -c "import catboost, pandas, numpy" 2>/dev/null; then
	echo "error: $PYTHON cannot import catboost, pandas and numpy." >&2
	echo "install them (versions as listed in src/gradient-boosting/requirements.txt):" >&2
	echo "  $PYTHON -m pip install catboost==1.2.10 pandas==3.0.6 numpy" >&2
	echo "or point PYTHON at an interpreter that has them, e.g. PYTHON=.venv/bin/python" >&2
	exit 1
fi

step() { echo; echo "==> $*"; }

step "0/4 generate synthetic raw mensa CSVs -> $WORK/mensa-csv"
"$PYTHON" "$HERE/make_sample_data.py" "$WORK/mensa-csv"

step "0/4 convert raw CSVs to canonical mensa JSON (schema v3)"
mkdir -p "$WORK/canonical" "$WORK/reports"
"$PYTHON" "$CONV/mensa_csv_to_json_conv.py" \
	--csv-dir "$WORK/mensa-csv" \
	--out "$WORK/canonical/mensa.json" \
	--report "$WORK/reports/mensa-validation.md"

step "1/4 process: canonical mensa JSON -> feature table"
mkdir -p "$WORK/features"
"$PYTHON" "$GB/process.py" --iteration "$ITER" \
	--mensa "$WORK/canonical/mensa.json" \
	--out "$WORK/features/iter$ITER.csv"

step "2/4 train: feature table -> model.cbm, run.json, predictions.csv"
"$PYTHON" "$GB/train.py" --iteration "$ITER" \
	--features "$WORK/features/iter$ITER.csv" \
	--model-dir "$MODEL_DIR"

step "3/4 score: frozen model -> predictions.csv (no retraining)"
"$PYTHON" "$GB/score.py" --iteration "$ITER" \
	--features "$WORK/features/iter$ITER.csv" \
	--model-dir "$MODEL_DIR"

step "4/4 report: predictions.csv -> metrics.json, per_component.csv"
"$PYTHON" "$GB/report.py" --iteration "$ITER" --model-dir "$MODEL_DIR"

echo
echo "done. synthetic outputs under $WORK (all numbers are fake):"
echo "  $WORK/mensa-csv/{2023,2024,2025,2026}.csv"
echo "  $WORK/canonical/mensa.json"
echo "  $WORK/features/iter$ITER.csv"
echo "  $MODEL_DIR/{model.cbm,run.json,predictions.csv,metrics.json,per_component.csv}"
