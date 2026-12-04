#!/bin/bash
# Helpers to run project experiments on a Colab VM via `colab exec` (no ssh needed).
#   colab_job.sh push  <session> <subdir>                 # zip local subdir (minus results) -> /content/<subdir>
#   colab_job.sh start <session> <subdir> <job> "<cmd>"   # detached: cd /content/<subdir> && cmd > /content/<job>.log
#   colab_job.sh tail  <session> <job> [n]                # last n lines of the job log (+ running/finished)
#   colab_job.sh pull  <session> <subdir> <path-in-subdir> # tar path, download, extract into <subdir>/colab_results/
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SCR="${TMPDIR:-/tmp}/colab_job"; mkdir -p "$SCR"
act="$1"; S="$2"
case "$act" in
  push)
    D="$3"; TMP=$(mktemp -d "$SCR/cj.XXXX")
    ( cd "$ROOT" && zip -qr "$TMP/src.zip" "$D" -x "$D/results/*" "$D/colab_results/*" "*/__pycache__/*" "*/.pytest_cache/*" "*.pyc" )
    colab upload -s "$S" "$TMP/src.zip" "/content/${D}_src.zip" >/dev/null
    printf 'import zipfile,shutil,os\nshutil.rmtree("/content/%s/__pycache__",ignore_errors=True)\nzipfile.ZipFile("/content/%s_src.zip").extractall("/content")\nprint("pushed", len(os.listdir("/content/%s")), "entries")\n' "$D" "$D" "$D" | colab exec -s "$S"
    ;;
  start)
    D="$3"; J="$4"; CMD="$5"
    cat > "$SCR/cj_start.py" <<EOF
import subprocess, shlex
import os
cmd = "cd /content/$D && ( " + $(printf '%s' "$CMD" | python3 -c 'import json,sys;print(json.dumps(sys.stdin.read()))') + " ) > /content/$J.log 2>&1; echo EXIT=\$? >> /content/$J.log"
if os.path.exists("/content/$J.log"):
    print("already started (log exists)")
else:
    open("/content/$J.log", "w").close()
    p = subprocess.Popen(["bash", "-lc", cmd], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("started pid", p.pid)
EOF
    for try in 1 2 3 4; do
      if colab exec -s "$S" -f "$SCR/cj_start.py" 2>"$SCR/cj_err.txt"; then break; fi
      echo "[retry $try]"; sleep 5
    done
    ;;
  tail)
    J="$3"; N="${4:-15}"
    for try in 1 2 3; do
      if printf 'import subprocess\nprint(subprocess.run(["bash","-lc","tail -n %s /content/%s.log; echo ---; uptime; free -g | head -2"],capture_output=True,text=True).stdout)\n' "$N" "$J" | colab exec -s "$S" 2>"$SCR/cj_err.txt"; then break; fi
      echo "[retry $try]"; sleep 5
    done
    ;;
  pull)
    D="$3"; P="$4"; TMP=$(mktemp -d "$SCR/cj.XXXX"); TAG=$(echo "$P" | tr '/' '_')
    printf 'import subprocess\nr=subprocess.run(["bash","-lc","cd /content/%s && tar czf /content/pull_%s.tgz %s && ls -la /content/pull_%s.tgz"],capture_output=True,text=True)\nprint(r.stdout,r.stderr)\n' "$D" "$TAG" "$P" "$TAG" | colab exec -s "$S"
    colab download -s "$S" "/content/pull_${TAG}.tgz" "$TMP/res.tgz" >/dev/null
    mkdir -p "$ROOT/$D/colab_results" && tar xzf "$TMP/res.tgz" -C "$ROOT/$D/colab_results"
    echo "pulled into $ROOT/$D/colab_results/$P"
    ;;
  *) echo "unknown action"; exit 1;;
esac
