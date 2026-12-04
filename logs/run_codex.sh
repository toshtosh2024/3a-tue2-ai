#!/bin/bash
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# usage: run_codex.sh <workdir> <name> <prompt>
cd $ROOT
codex exec --skip-git-repo-check -m gpt-6.2-astra -c model_reasoning_effort="high" -s workspace-write \
  -C "$ROOT/$1" --add-dir $ROOT/logs \
  -o "logs/$2_last.md" "$3" > "logs/$2.log" 2>&1
echo "exit $?" >> "logs/$2.log"
