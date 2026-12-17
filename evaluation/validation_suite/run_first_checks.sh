#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
project_dir="${QAMR_PROJECT_DIR:-$HOME/jpeg_artifact/pro}"
data_dir="${QAMR_DATA_ROOT:-$HOME/jpeg_artifact/data/val_datasets}"
train_dir="${QAMR_TRAIN_ROOT:-$project_dir/data/train_extended}"
run_dir="$project_dir/qamr_validation_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$run_dir"
printf '%s\n' "$run_dir" > latest_run.txt
printf 'Experiment outputs: %s\n' "$run_dir"
python -u preflight.py --project "$project_dir" --data-root "$data_dir" \
  --train-root "$train_dir" --out "$run_dir" 2>&1 | tee "$run_dir/preflight.log"
overlap_status=0
python -u overlap_audit.py --train-root "$train_dir" --data-root "$data_dir" --include-kodak \
  --out "$run_dir/overlap" 2>&1 | tee "$run_dir/overlap.log" || overlap_status=$?
printf 'Overlap exit status: %s (see report.json; 3 means exact overlap detected)\n' "$overlap_status"
python -u jpeg_calibration.py --data-root "$data_dir" \
  --benches LIVE1,BSDS500,Urban100 --qfs 10,20,30,40 \
  --out "$run_dir/calibration" 2>&1 | tee "$run_dir/calibration.log"
printf '\nFinished first checks. Review these files:\n'
printf '%s\n' "$run_dir/overlap/report.json" \
  "$run_dir/overlap/exact_matches.csv" \
  "$run_dir/overlap/perceptual_candidates.csv" \
  "$run_dir/calibration/jpeg_summary.csv" \
  "$run_dir/calibration/jpeg_vs_published.csv"
printf 'Use this shared-input manifest for the baseline experiment:\n%s\n' \
  "$run_dir/calibration/manifest.json"
if (( overlap_status != 0 )); then exit "$overlap_status"; fi
