#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$HOME/QAMR_FINAL_V2"
OUT="$ROOT/paper_results"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate jpeg_restoration
mkdir -p "$OUT/visuals" "$OUT/quantitative" "$OUT/scripts"
cp "$HERE"/*.py "$HERE"/*.txt "$HERE/run_paper_results.sh" "$OUT/scripts/"
python "$HERE/build_visual_figures.py" --archive "$HOME/QAMR_FINAL_VISUALS.zip" --out "$OUT/visuals"
python "$HERE/build_quantitative.py" --root "$ROOT" --out "$OUT/quantitative"
echo "Paper results saved: $OUT"
