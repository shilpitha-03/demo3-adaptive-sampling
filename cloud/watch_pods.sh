#!/usr/bin/env bash
# Periodic check of the demo3-* pods (run on the laptop, detached), e.g.:
#     MAX_HOURS=4 INTERVAL=900 setsid nohup bash cloud/watch_pods.sh >> $HOME/Documents/demo3/runs/runpod_watch.log 2>&1 < /dev/null &
# Every INTERVAL s (default 3600): cloud/pod_cap.py logs each demo3-* pod (age, cap, steps, speed,
# projected finish) and the balance, extends the cap of a pod that is training normally but would
# not finish within it (projected finish + 45 min, up to CAP_MAX_HOURS = 6 h, only if the balance
# covers all running pods), prints "ASK USER:" lines otherwise, and asks for deletion of any pod past
# its cap. Pods not named demo3-* are never touched. Exits when no demo3-* pod is left.
# Reads the API key from $HOME/.secrets/demo3.env each time.
set -uo pipefail
RUNPODCTL=${RUNPODCTL:-$HOME/.local/bin/runpodctl}
export RUNPODCTL MAX_HOURS=${MAX_HOURS:-4}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TMP=$(mktemp)
while true; do
  source "$HOME/.secrets/demo3.env"; export RUNPOD_API_KEY
  "$RUNPODCTL" pod list > "$TMP" 2>/dev/null
  BAL=$("$RUNPODCTL" me 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin)["clientBalance"])' 2>/dev/null || echo 0)
  echo "== $(date -u '+%F %T') UTC"
  if ! python3 -c 'import json,sys; sys.exit(0 if any(p.get("name","").startswith("demo3-") for p in json.load(open(sys.argv[1]))) else 1)' "$TMP"; then
    echo "no demo3-* pods left; watcher exits"; rm -f "$TMP"; exit 0
  fi
  python3 "$HERE/pod_cap.py" "$TMP" "$BAL" | while read -r line; do
    echo "$line"
    if [[ $line == DELETE* ]]; then
      id=$(echo "$line" | awk '{print $2}')
      "$RUNPODCTL" pod delete "$id" > /dev/null 2>&1 || "$RUNPODCTL" remove pod "$id" > /dev/null 2>&1
      echo "   deleted $id"
    fi
  done
  unset RUNPOD_API_KEY GH_TOKEN
  sleep "${INTERVAL:-3600}"
done
