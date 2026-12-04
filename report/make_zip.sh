#!/bin/bash
# Build the source zip for submission: src/<problem>/... plus the report build/analysis scripts.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT="$ROOT/report/src.zip"
STAGE=$(mktemp -d)
mkdir -p "$STAGE/src" "$(dirname "$OUT")"
for d in q2_tom q3_ec q4_komachi q5_hp3d q6_triangle; do
  rsync -a --exclude '__pycache__' --exclude '.pytest_cache' --exclude '*.pyc' \
    --exclude '.torchinductor_cache' --exclude '.triton_cache' --exclude '.parallel' \
    --exclude 'colab_results/results/*.jsonl' --exclude 'colab_results/results/tune/*.jsonl' --exclude 'figures_*/*_evals_*' --exclude 'q5_hp3d/results/quick' --exclude 'results/main.jsonl' \
    "$ROOT/$d" "$STAGE/src/"
done
mkdir -p "$STAGE/src/report"
rsync -a "$ROOT/report/build.py" "$ROOT/report/analysis" "$ROOT/report/make_zip.sh" "$STAGE/src/report/"
mkdir -p "$STAGE/src/tools"; cp "$ROOT/logs/colab_job.sh" "$ROOT/logs/run_kiro.sh" "$ROOT/logs/run_opencode.sh" "$STAGE/src/tools/" 2>/dev/null || true
# replace the local checkout path (contains the user name) in text files of the staged copy
grep -rlI "$ROOT" "$STAGE/src" | while read -r f; do LC_ALL=C sed -i '' "s#$ROOT#<repo>#g" "$f"; done
rm -f "$OUT"; (cd "$STAGE" && zip -qr "$OUT" src)
rm -rf "$STAGE"; ls -la "$OUT"
