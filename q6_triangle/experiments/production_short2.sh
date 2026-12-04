#!/usr/bin/env bash
# Second time-boxed stage (integrator): E8 was cut after the standard-GA shards finished
# (the Lamarck+gradient shards needed ~25 min each). Each experiment gets a wall-clock cap;
# when the cap is hit its process group is killed and the next experiment starts.
set -uo pipefail
PY="${PYTHON_BIN:-python3}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${ROOT_DIR}/${RESULTS_DIR:-results/production}"
export TORCHINDUCTOR_CACHE_DIR="${ROOT_DIR}/.torchinductor_cache" TRITON_CACHE_DIR="${ROOT_DIR}/.triton_cache"
COMMON=(--workers 8 --device cuda --out-dir "$OUT" --size 128 --pop-size 80 --n-triangles 50
        --mut-mode one_triangle --replacement plus --compile on --compile-mode default)
IMG3=(--images astronaut chelsea geometric)
run() { local cap="$1" exp="$2" budget="$3"; shift 3; echo "[SHORT2] $(date +%T) $exp budget=$budget cap=${cap}s";
        setsid "$PY" "$ROOT_DIR/run_parallel.py" --exp "$exp" --budget "$budget" "${COMMON[@]}" "$@" &
        local pid=$! t=0
        while kill -0 $pid 2>/dev/null; do sleep 5; t=$((t+5)); if [ $t -ge $cap ]; then echo "[SHORT2] $exp hit cap"; kill -- -$pid 2>/dev/null; sleep 3; kill -9 -- -$pid 2>/dev/null; fi; done
        wait $pid; echo "[SHORT2] $(date +%T) $exp done rc=$?"; }
run 420 E1 60000 --seeds 0 1 "${IMG3[@]}"
run 420 E3 60000 --metric lab --seeds 0 1 "${IMG3[@]}"
run 480 E4 40000 --metric lab --e4-n-max 150 --seeds 0 1 "${IMG3[@]}"
run 420 E5 40000 --metric l1 --seeds 0 --images astronaut geometric
run 600 E6 20000 --metric l1 --seeds 0 "${IMG3[@]}"
run 480 E2 40000 --metric lab --seeds 0 "${IMG3[@]}"
"$PY" "$ROOT_DIR/plot_results.py" --exp all --results-dir "$OUT"
echo "[SHORT2] $(date +%T) all done"
