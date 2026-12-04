#!/usr/bin/env bash
set -euo pipefail

# Production budgets. Override any value in the environment after benchmarking L4 throughput.
E1_BUDGET="${E1_BUDGET:-120000}"
E2_BUDGET="${E2_BUDGET:-100000}"
E3_BUDGET="${E3_BUDGET:-150000}"
E4_BUDGET="${E4_BUDGET:-60000}"
E5_BUDGET="${E5_BUDGET:-80000}"
E6_BUDGET="${E6_BUDGET:-40000}"
E8_BUDGET="${E8_BUDGET:-300000}"
WORKERS="${WORKERS:-8}"
MUT_MODE="${MUT_MODE:-one_triangle}"
REPLACEMENT="${REPLACEMENT:-plus}"
COMPILE="${COMPILE:-auto}"
TORCH_COMPILE_MODE="${TORCH_COMPILE_MODE:-default}"

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
SIZE="${SIZE:-128}"
POP_SIZE="${POP_SIZE:-80}"
N_TRIANGLES="${N_TRIANGLES:-50}"
SEEDS="${SEEDS:-0 1 2}"
IMAGES="${IMAGES:-astronaut chelsea coffee geometric}"
RESULTS_DIR="${RESULTS_DIR:-results/production}"
SMOKE="${SMOKE:-0}"
DRY_RUN="${DRY_RUN:-0}"
OVERWRITE="${OVERWRITE:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Keep Inductor/Triton artifacts outside individual shard outputs so spawn workers
# can reuse kernels compiled by earlier workers on the same Colab VM.
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${ROOT_DIR}/.torchinductor_cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${ROOT_DIR}/.triton_cache}"
mkdir -p "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Required venv Python is not executable: ${PYTHON_BIN}" >&2
  exit 2
fi

if [[ "${SMOKE}" == "1" ]]; then
  DEVICE="cpu"
  SIZE="32"
  POP_SIZE="8"
  N_TRIANGLES="6"
  SEEDS="0"
  IMAGES="geometric"
  RESULTS_DIR="${RESULTS_DIR_SMOKE:-results/smoke}"
  E1_BUDGET="${SMOKE_BUDGET:-64}"
  E2_BUDGET="${SMOKE_BUDGET:-64}"
  E3_BUDGET="${SMOKE_BUDGET:-64}"
  E4_BUDGET="${SMOKE_BUDGET:-64}"
  E5_BUDGET="${SMOKE_BUDGET:-64}"
  E6_BUDGET="${SMOKE_BUDGET:-64}"
  E8_BUDGET="${SMOKE_BUDGET:-64}"
fi

read -r -a SEED_ARGS <<< "${SEEDS}"
read -r -a IMAGE_ARGS <<< "${IMAGES}"
COMMON=(
  --workers "${WORKERS}"
  --device "${DEVICE}"
  --out-dir "${ROOT_DIR}/${RESULTS_DIR}"
  --size "${SIZE}"
  --pop-size "${POP_SIZE}"
  --n-triangles "${N_TRIANGLES}"
  --mut-mode "${MUT_MODE}"
  --replacement "${REPLACEMENT}"
  --compile "${COMPILE}"
  --compile-mode "${TORCH_COMPILE_MODE}"
  --seeds "${SEED_ARGS[@]}"
  --images "${IMAGE_ARGS[@]}"
)
RUNNER_FLAGS=()
E2_FLAGS=(--metric lab)
if [[ "${SMOKE}" == "1" ]]; then
  E2_FLAGS+=(--e2-pop-list 8 --e2-n-list 6)
fi
if [[ "${DRY_RUN}" == "1" ]]; then
  RUNNER_FLAGS+=(--dry-run)
fi
if [[ "${OVERWRITE}" == "1" ]]; then
  RUNNER_FLAGS+=(--overwrite)
fi

run_experiment() {
  local exp="$1"
  local budget="$2"
  shift 2
  echo "[PRODUCTION] ${exp}: budget=${budget} workers=${WORKERS} device=${DEVICE}"
  "${PYTHON_BIN}" "${ROOT_DIR}/run_parallel.py" \
    --exp "${exp}" --budget "${budget}" "${COMMON[@]}" "${RUNNER_FLAGS[@]}" "$@"
}

run_experiment E1 "${E1_BUDGET}"
run_experiment E2 "${E2_BUDGET}" "${E2_FLAGS[@]}"
run_experiment E3 "${E3_BUDGET}" --metric lab
run_experiment E4 "${E4_BUDGET}" --metric lab --e4-n-max 150
run_experiment E5 "${E5_BUDGET}" --metric l1
run_experiment E6 "${E6_BUDGET}" --metric l1
run_experiment E8 "${E8_BUDGET}" --metric l1 --e8-budget "${E8_BUDGET}"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[DRY_RUN] ${PYTHON_BIN} ${ROOT_DIR}/plot_results.py --exp all --results-dir ${ROOT_DIR}/${RESULTS_DIR}"
else
  "${PYTHON_BIN}" "${ROOT_DIR}/plot_results.py" --exp all --results-dir "${ROOT_DIR}/${RESULTS_DIR}"
fi
