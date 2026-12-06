#!/usr/bin/env bash
# Pod entry point, fetched and run by the pod's start command (cloud/launch_pod.sh):
# clone the repo (branch cloud/runpod) with GH_TOKEN, then cloud/run_seed.sh $ARM $SEED.
# Pod env vars: GH_TOKEN, ARM, SEED, NVIDIA_DRIVER_CAPABILITIES=all. Output goes to the container log.
set -uo pipefail
: "${ARM:?}" "${SEED:?}" "${GH_TOKEN:?}"
BRANCH=${CODE_BRANCH:-cloud/runpod}
DIR=/root/work/demo3
mkdir -p /root/work
echo "[pod_start $(date -u +%H:%M:%S)] arm $ARM seed $SEED, cloning $BRANCH"
git config --global credential.helper '!f() { echo username=x-access-token; echo "password=$GH_TOKEN"; }; f'
[ -d "$DIR/.git" ] || git clone -q -b "$BRANCH" https://github.com/shilpitha-03/demo3-adaptive-sampling.git "$DIR" \
  || { echo "[pod_start] FAIL: git clone"; sleep 1800; runpodctl remove pod "${RUNPOD_POD_ID:-}"; exit 1; }
exec bash "$DIR/cloud/run_seed.sh" "$ARM" "$SEED"
