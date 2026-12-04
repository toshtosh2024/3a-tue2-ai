#!/bin/bash
# Colab production for Q4 (8 vCPU / 50 GB). Runs <= 8 processes concurrently.
set -u
mkdir -p production/logs
for n in 4 5 6 7 8 9; do
  python -B experiment.py search --n $n --seconds 30 --memory-mib 4096 --out production/matrix_n$n --resume > production/logs/matrix_n$n.log 2>&1 &
done
python -B experiment.py precision --n 7 8 9 --modes ordered free --concat 5 --max-size 5 --max-cost 12 --value-limit 1e9 --multiple 256 --seconds 600 --memory-mib 8192 --out production/precision --resume > production/logs/precision.log 2>&1 &
python -B experiment.py precision --n 9 --modes ordered --concat 9 --max-size 8 --max-cost 16 --value-limit 1e10 --multiple 1024 --seconds 1200 --memory-mib 12288 --out production/all-splits --resume > production/logs/allsplits.log 2>&1 &
wait
python -B experiment.py search --n 7 8 9 --algorithms astar ida --heuristics h2 h3 --eps 1e-5 1e-6 --seconds 180 --memory-mib 4096 --out production/deep --resume > production/logs/deep.log 2>&1
echo ALLDONE
