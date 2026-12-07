#!/usr/bin/env bash
# Periodic check of the demo3-* pods (run on the laptop, detached; e.g. MAX_HOURS=4 INTERVAL=900):
#     setsid nohup bash cloud/watch_pods.sh > $HOME/Documents/demo3/runs/runpod_watch.log 2>&1 < /dev/null &
# Every INTERVAL s (default 3600): logs each demo3-* pod (status, age, $/h) and the account balance, and deletes any demo3-*
# pod older than MAX_HOURS (default 10). Pods not named demo3-* are never touched.
# Exits when no demo3-* pod is left. Reads the API key from $HOME/.secrets/demo3.env each time.
set -uo pipefail
MAX_HOURS=${MAX_HOURS:-10}
RUNPODCTL=${RUNPODCTL:-$HOME/.local/bin/runpodctl}
PODS_PY=$(cat <<'EOF'
import json, sys, datetime as dt
pods = [p for p in json.load(sys.stdin) if p.get("name", "").startswith("demo3-")]
now = dt.datetime.now(dt.timezone.utc)
for p in pods:
    age = (now - dt.datetime.fromisoformat(p["createdAt"].replace("Z", "+00:00"))).total_seconds() / 3600
    print(p["id"], p["name"], f"{age:.2f}", p.get("costPerHr"), f"{p.get('desiredStatus')}/{p.get('runtimeStatus')}")
EOF
)
BAL_PY=$(cat <<'EOF'
import json, sys
d = json.load(sys.stdin)
print(f"balance ${d['clientBalance']:.2f}, account spend ${d['currentSpendPerHr']:.2f}/h")
EOF
)
while true; do
  source "$HOME/.secrets/demo3.env"; export RUNPOD_API_KEY
  OUT=$("$RUNPODCTL" pod list 2>/dev/null | python3 -c "$PODS_PY")
  BAL=$("$RUNPODCTL" me 2>/dev/null | python3 -c "$BAL_PY" 2>/dev/null)
  echo "== $(date -u '+%F %T') UTC, $BAL"
  [ -z "$OUT" ] && { echo "no demo3-* pods left; watcher exits"; exit 0; }
  while read -r id name age cost status; do
    echo "   $name ($id): ${age} h, \$$cost/h, $status"
    if python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)" "$age" "$MAX_HOURS"; then
      echo "   -> older than $MAX_HOURS h: deleting $id"
      "$RUNPODCTL" pod delete "$id" > /dev/null 2>&1 || "$RUNPODCTL" remove pod "$id" > /dev/null 2>&1
    fi
  done <<< "$OUT"
  unset RUNPOD_API_KEY GH_TOKEN
  sleep "${INTERVAL:-3600}"
done
