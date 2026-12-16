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
# replace the local checkout path (contains the user name) in text files of the staged copy (portable across macOS & Linux)
python3 - "$ROOT" "$STAGE/src" <<'PY'
import pathlib, sys
root_bytes = sys.argv[1].encode("utf-8")
stage_src = pathlib.Path(sys.argv[2])
for p in stage_src.rglob("*"):
    if not p.is_file() or p.is_symlink():
        continue
    data = p.read_bytes()
    if b"\x00" in data or root_bytes not in data:
        continue
    p.write_bytes(data.replace(root_bytes, b"<repo>"))
PY
rm -f "$OUT"
if command -v zip >/dev/null 2>&1; then
  (cd "$STAGE" && zip -qr "$OUT" src)
else
  (cd "$STAGE" && python3 -m zipfile -c "$OUT" src)
fi
rm -rf "$STAGE"; ls -la "$OUT"
