#!/usr/bin/env bash
# Time-boxed production run (~30-40 min on one Colab L4), written by the integrator (Claude)
# after the L4 benchmark (torch.compile: ~19k evals/s single process, ~26k evals/s with 8 workers).
# Fewer seeds/images than experiments/production.sh; E8 first because IEC seeds from it.
set -uo pipefail
PY="${PYTHON_BIN:-python3}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${ROOT_DIR}/${RESULTS_DIR:-results/production}"
export TORCHINDUCTOR_CACHE_DIR="${ROOT_DIR}/.torchinductor_cache" TRITON_CACHE_DIR="${ROOT_DIR}/.triton_cache"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
COMMON=(--workers 8 --device cuda --out-dir "$OUT" --size 128 --pop-size 80 --n-triangles 50
        --mut-mode one_triangle --replacement plus --compile on --compile-mode default)
IMG3=(--images astronaut chelsea geometric)
run() { local exp="$1" budget="$2"; shift 2; echo "[SHORT] $(date +%T) $exp budget=$budget";
        "$PY" "$ROOT_DIR/run_parallel.py" --exp "$exp" --budget "$budget" "${COMMON[@]}" "$@"; echo "[SHORT] $(date +%T) $exp done rc=$?"; }
run E8 250000 --metric l1 --e8-budget 250000 --seeds 0 "${IMG3[@]}"
run E1 60000 --seeds 0 1 "${IMG3[@]}"
run E3 80000 --metric lab --seeds 0 1 "${IMG3[@]}"
run E4 40000 --metric lab --e4-n-max 150 --seeds 0 1 "${IMG3[@]}"
run E6 40000 --metric l1 --seeds 0 1 "${IMG3[@]}"
run E2 50000 --metric lab --seeds 0 1 "${IMG3[@]}"
run E5 40000 --metric l1 --seeds 0 --images astronaut geometric
"$PY" "$ROOT_DIR/plot_results.py" --exp all --results-dir "$OUT"
echo "[SHORT] $(date +%T) all done"
