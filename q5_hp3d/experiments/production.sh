#!/usr/bin/env bash
# Colab: bash experiments/production.sh ; local smoke: bash experiments/production.sh --quick
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin=${PYTHON:-python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=results
workers=8
main_seqs=(easy20 UM36 UM48 UM64 H{1..10})
sweep_seqs=(UM48 H1 H8)
main_seeds=({0..9})
sweep_seeds=({0..4})
representatives=(easy20 UM48 H1 H8)
population=100
main_budget=2000000
sweep_budget=1000000

if [[ $# == 1 && $1 == --quick ]]; then
    out=results/quick
    workers=1
    main_seqs=(UM48)
    sweep_seqs=(UM48)
    representatives=(UM48)
    main_seeds=(0)
    sweep_seeds=(0)
    population=8
    main_budget=20000
    sweep_budget=20000
elif [[ $# != 0 ]]; then
    echo "Usage: $0 [--quick]" >&2
    exit 2
fi

run_suite() {
    "$python_bin" run_suite.py --workers "$workers" --population "$population" \
        --budget evals --epsilon 0.001 "$@"
}
run_suite --sequences "${main_seqs[@]}" --algorithms darwin baldwin lamarck \
    --seeds "${main_seeds[@]}" --max-evals "$main_budget" --steps 32 --out "$out/main.jsonl"
for steps in 1 4 16 64; do
    run_suite --sequences "${sweep_seqs[@]}" --algorithms baldwin lamarck \
        --seeds "${sweep_seeds[@]}" --max-evals "$sweep_budget" --steps "$steps" \
        --out "$out/learning_budget.jsonl"
done
for writeback in 0.1 0.25 0.5; do
    run_suite --sequences "${sweep_seqs[@]}" --algorithms partial \
        --seeds "${sweep_seeds[@]}" --max-evals "$sweep_budget" --steps 32 \
        --writeback "$writeback" --out "$out/partial_lamarck.jsonl"
done
"$python_bin" analyze.py "$out/main.jsonl" "$out/learning_budget.jsonl" "$out/partial_lamarck.jsonl" \
    --out "$out" --split-by-input --representatives "${representatives[@]}"
