#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
test -f latest_run.txt || { printf 'Run run_first_checks.sh first.\n' >&2; exit 2; }
run_dir="$(cat latest_run.txt)"
project_dir="${QAMR_PROJECT_DIR:-$HOME/jpeg_artifact/pro}"
python -u paired_benchmark.py --manifest "$run_dir/calibration/manifest.json" \
  --project "$project_dir" --benches LIVE1 --qfs 10,20,30,40 \
  --methods FBCNN,JDEC,QAMR --out "$run_dir/paired_live1_qf10_40" --resume \
  2>&1 | tee "$run_dir/paired_live1_qf10_40.log"
analysis_dir="$run_dir/paired_analysis_$(date +%Y%m%d_%H%M%S)"
python -u paired_analysis.py --csv "$run_dir/paired_live1_qf10_40/paired_scores.csv" \
  --candidate QAMR --baselines FBCNN,JDEC --out "$analysis_dir" \
  2>&1 | tee "$run_dir/paired_analysis.log"
printf 'Saved paired results and confidence intervals to:\n%s\n' "$analysis_dir"
