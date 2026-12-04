#!/bin/bash
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# usage: run_kiro.sh <workdir> <name> <model> <prompt>
cd "$ROOT/$1" || exit 1
kiro-cli chat --no-interactive --trust-all-tools --trust-workspace --model "$3" "$4" > "$ROOT/logs/$2.log" 2>&1
echo "exit $?" >> "$ROOT/logs/$2.log"
