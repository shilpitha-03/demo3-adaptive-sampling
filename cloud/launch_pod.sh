#!/usr/bin/env bash
# Create one on-demand RunPod pod that runs cloud/run_seed.sh <arm> <seed> (run on the laptop).
#     source $HOME/.secrets/demo3.env && bash cloud/launch_pod.sh <arm> <seed> [COMMUNITY|SECURE]
# Pod: GPU $GPU (default RTX 4090), on-demand (runpodctl pod create has no spot option), CUDA >= 13.0
# driver (torch 2.14.1+cu130), 60 GB container disk, env GH_TOKEN/ARM/SEED/NVIDIA_DRIVER_CAPABILITIES=all.
# The start command fetches cloud/pod_start.sh from branch cloud/runpod (so both cloud/runpod and
# exp/stage-sampler must be pushed), runs it in the background and keeps the image's /start.sh (sshd)
# in the foreground. Prints only id/name/GPU/price/RAM, never the env.
set -euo pipefail
ARM=${1:?usage: launch_pod.sh <arm> <seed> [COMMUNITY|SECURE]}
SEED=${2:?}
CLOUD=${3:-COMMUNITY}
GPU=${GPU:-NVIDIA GeForce RTX 4090}
IMAGE=${IMAGE:-runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404}  # plain fallback: IMAGE=ubuntu:24.04 (torch wheels bring their own CUDA)
RUNPODCTL=${RUNPODCTL:-$HOME/.local/bin/runpodctl}
# DC=<datacenter id> (optional) pins the pod to one datacenter, e.g. to retry on a different one
: "${RUNPOD_API_KEY:?source the secrets file first}" "${GH_TOKEN:?source the secrets file first}"
export RUNPOD_API_KEY

ENV_JSON=$(python3 -c 'import json,os,sys; print(json.dumps(dict(GH_TOKEN=os.environ["GH_TOKEN"], ARM=sys.argv[1], SEED=sys.argv[2], NVIDIA_DRIVER_CAPABILITIES="all")))' "$ARM" "$SEED")
# $GH_TOKEN below is expanded inside the pod, not here
START='bash -c '"'"'command -v curl > /dev/null || (apt-get update -qq && apt-get install -y -qq curl ca-certificates git > /dev/null); curl -fsSL -H "Authorization: Bearer $GH_TOKEN" -H "Accept: application/vnd.github.raw" "https://api.github.com/repos/shilpitha-03/demo3-adaptive-sampling/contents/cloud/pod_start.sh?ref=cloud%2Frunpod" -o /pod_start.sh && (bash /pod_start.sh &); if [ -x /start.sh ]; then exec /start.sh; else exec sleep infinity; fi'"'"

"$RUNPODCTL" pod create --name "demo3-${ARM}-s${SEED}" --gpu-id "$GPU" --gpu-count 1 \
  --cloud-type "$CLOUD" --image "$IMAGE" --container-disk-in-gb 60 --min-cuda-version 13.0 \
  --ports "22/tcp" --env "$ENV_JSON" --docker-args "$START" ${DC:+--data-center-ids "$DC"} 2>&1 \
  | python3 -c '
import json, sys
raw = sys.stdin.read()
try:
    p = json.loads(raw)
except Exception:
    # error text: drop anything that looks like it could echo the env
    print("\n".join(l for l in raw.splitlines() if "TOKEN" not in l and "env" not in l.lower())[:2000]); sys.exit(1)
keep = ("id", "name", "gpuId", "costPerHr", "memoryInGb", "vcpuCount", "containerDiskInGb", "desiredStatus", "machineId")
print(json.dumps({k: p.get(k) for k in keep}) if p.get("id") else json.dumps({k: v for k, v in p.items() if k.lower() not in ("env", "dockerargs")})[:1500]); sys.exit(0 if p.get("id") else 1)'
