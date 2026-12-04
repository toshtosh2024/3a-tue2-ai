#!/bin/bash
# Pilot tuning (Colab): local-search tie-break epsilon x learning steps, 300k evals.
set -u
OUT=results/tune; mkdir -p $OUT
for eps in 0 0.001; do for st in 4 32; do
  python run_suite.py --sequences H1 H8 easy20 --algorithms baldwin lamarck --seeds 0 1 2 \
    --max-evals 300000 --population 60 --steps $st --epsilon $eps --workers 8 --out $OUT/eps${eps}_steps${st}.jsonl
done; done
for pop in 60 200; do
  python run_suite.py --sequences H1 H8 easy20 --algorithms darwin --seeds 0 1 2 \
    --max-evals 300000 --population $pop --workers 8 --out $OUT/darwin_pop${pop}.jsonl
done
