#!/bin/bash
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# usage: run_opencode.sh <workdir> <name> <model#variant> <prompt>
cd "$ROOT/$1" || exit 1
opencode run --auto --archived --title "$2" -m "$3" "$4" > "$ROOT/logs/$2.log" 2>&1
echo "exit $?" >> "$ROOT/logs/$2.log"
