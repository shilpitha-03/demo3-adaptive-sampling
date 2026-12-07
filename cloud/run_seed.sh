#!/usr/bin/env bash
# One training seed on a RunPod pod, then results -> GitHub, checkpoints -> release asset, pod deleted.
#     bash cloud/run_seed.sh <arm> <seed>        arm: uniform|1, fixed|2, adaptive|3
# Runs cloud/bootstrap.sh first (unless it already succeeded on this pod), then the exact laptop
# launcher (docs/RUN_ARM_SEEDS.md §5): same 300k-step command, only seed/exp_name/run dir and the
# arm's sampler overrides differ. Arm 3 = final design (experiments/arms/README.md, "Arm 3 design history").
# On exit:
#   - eval.csv, train.csv, gpu_temp.csv, config.yaml, overrides.yaml, commit.txt, command.txt,
#     train_log_tail.txt, machine.txt, pip.txt, curves.png -> results/<arm>/seed<N>_runpod/ on branch
#     results/runpod-<arm>-seed<N>, pushed;
#   - models/ (agent_*.pt, disc_*.pt) -> release ckpt-<arm>-seed<N>-runpod, asset models_<arm>_seed<N>_runpod.tar;
#   - the pod deletes itself (runpodctl remove pod $RUNPOD_POD_ID); after a 30-min pause if anything failed.
# Needs GH_TOKEN as a pod env var; it is never printed or written to the repo.
set -uo pipefail

ARM_IN=${1:?usage: run_seed.sh <arm> <seed>}
SEED=${2:?usage: run_seed.sh <arm> <seed>}
case $ARM_IN in
  uniform|1)  ARM=uniform;  SAMPLER_ARGS=() ;;  # baseline launcher had no sampler override
  fixed|2)    ARM=fixed;    SAMPLER_ARGS=(sampler=fixed) ;;
  adaptive|3) ARM=adaptive; SAMPLER_ARGS=(sampler=adaptive stage_sampler.success_share=floor
                                          stage_sampler.lam=0 stage_sampler.eps=0.05 stage_sampler.window=64) ;;
  *) echo "unknown arm $ARM_IN" >&2; exit 2 ;;
esac
[[ $SEED =~ ^[0-9]+$ ]] || { echo "bad seed $SEED" >&2; exit 2; }

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
GH_REPO=shilpitha-03/demo3-adaptive-sampling
WORK=${WORK:-/root/work}
NAME=${ARM}_seed${SEED}_runpod
RUN=$WORK/runs/$NAME
DEMOS=$WORK/demos/stack-cube-rgb-25.pkl
PY=${CONDA_DIR:-/root/miniconda3}/envs/demo3/bin/python
BRANCH=results/runpod-${ARM}-seed${SEED}
RESULTS_DIR=results/$ARM/seed${SEED}_runpod
TAG=ckpt-${ARM}-seed${SEED}-runpod
FAILED=0
log() { echo "[run_seed $(date -u +%H:%M:%S)] $*"; }
fail() { log "FAIL: $*"; FAILED=1; }

# git auth from the env var at call time: nothing token-related is stored on disk
git config --global credential.helper '!f() { echo username=x-access-token; echo "password=$GH_TOKEN"; }; f'
git config --global user.name "demo3 runpod"
git config --global user.email "demo3-runpod@users.noreply.github.com"

finish() {
  if [ "$FAILED" != 0 ]; then
    log "something failed: pausing 30 min before deleting the pod (inspect with runpodctl pod logs / ssh)"
    sleep 1800
  fi
  log "deleting pod ${RUNPOD_POD_ID:-?}"
  runpodctl remove pod "${RUNPOD_POD_ID:-}" 2>&1 | tail -2 \
    || runpodctl pod delete "${RUNPOD_POD_ID:-}" 2>&1 | tail -2
  sleep 600  # if deletion failed, the pod stays visible in `runpodctl pod list` for the local watcher
}

# ---- 0. bootstrap --------------------------------------------------------------------------------
if [ ! -e "$WORK/.bootstrap_ok" ]; then
  bash "$REPO/cloud/bootstrap.sh"; BRC=$?
  if [ "$BRC" = 3 ]; then  # BAD HOST: delete at once, no pause
    log "BAD HOST: deleting the pod now"
    runpodctl remove pod "${RUNPOD_POD_ID:-}" 2>&1 | tail -2 || runpodctl pod delete "${RUNPOD_POD_ID:-}" 2>&1 | tail -2
    sleep 600; exit 3
  elif [ "$BRC" != 0 ]; then
    fail "bootstrap"
    finish
    exit 1
  fi
fi
[ -s "$WORK/cuda_fix.env" ] && source "$WORK/cuda_fix.env"  # CUDA fix found by bootstrap 3b
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export VK_DRIVER_FILES=$VK_ICD_FILENAMES
export CUDA_VISIBLE_DEVICES=0
unset PYTHONPATH

# ---- 1. train (same launcher as the laptop runs) -------------------------------------------------
if [ -e "$RUN/train.log" ]; then fail "refusing to overwrite $RUN"; finish; exit 1; fi
mkdir -p "$RUN"
cd "$REPO"
git fetch -q origin exp/stage-sampler || true
{
  git rev-parse HEAD
  git rev-parse --abbrev-ref HEAD
  echo "exp/stage-sampler $(git rev-parse origin/exp/stage-sampler 2>/dev/null)"
  if git diff --quiet origin/exp/stage-sampler HEAD -- demo3/ 2>/dev/null; then
    echo "demo3/ identical to origin/exp/stage-sampler"
  else
    echo "demo3/ DIFFERS from origin/exp/stage-sampler"
  fi
} > "$RUN/commit.txt"
git status --short > "$RUN/git_status.txt"
ARGS=(
  task=ms-stack-cube-semi obs=rgb steps=300000 buffer_size=150000
  n_demos=25 demo_path=$DEMOS
  maniskill.ik_solver=pseudo_inverse use_learned_reward=true
  eval_freq=5000 eval_episodes=32 save_freq=50000 log_in_run_dir=true
  seed=$SEED save_csv=true "${SAMPLER_ARGS[@]}" exp_name=$NAME
  hydra.run.dir=$RUN
)
echo "python -u demo3/train.py ${ARGS[*]}" > "$RUN/command.txt"
{
  echo "pod ${RUNPOD_POD_ID:-?} ($(hostname)), RunPod"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  echo "CPUs $(nproc), MemTotal $(awk '/MemTotal/ {printf "%.0f GB", $2/1e6}' /proc/meminfo), cgroup memory.max $(cat /sys/fs/cgroup/memory.max 2>/dev/null)"
  grep -m1 "model name" /proc/cpuinfo
} > "$RUN/machine.txt"
"$PY" -m pip freeze > "$RUN/pip.txt" 2>/dev/null

nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,memory.used,utilization.gpu \
  --format=csv -l 60 > "$RUN/gpu_temp.csv" &
GPU_LOG=$!
log "train: $(cat "$RUN/command.txt")"
/usr/bin/time -v "$PY" -u demo3/train.py "${ARGS[@]}" > "$RUN/train.log" 2>&1 &
TRAIN=$!
tail -n +1 -F "$RUN/train.log" 2>/dev/null &  # stream to the container log (runpodctl pod logs)
TAIL=$!
( sleep 90; cp "$RUN/.hydra/config.yaml" "$RUN/config.yaml" ) &
wait $TRAIN
RC=$?
echo "EXIT $RC" >> "$RUN/train.log"
sleep 2; kill $TAIL $GPU_LOG 2>/dev/null
cp "$RUN/.hydra/config.yaml" "$RUN/config.yaml" 2>/dev/null
[ "$RC" = 0 ] || fail "training exited with $RC"
log "training finished: EXIT $RC"

# ---- 2. results -> branch results/runpod-<arm>-seed<N> -------------------------------------------
"$PY" tools/plot_run.py "$RUN" > /dev/null 2>&1 || log "plot_run.py failed (no curves.png)"
git switch -q -c "$BRANCH" || fail "git switch -c $BRANCH"
mkdir -p "$RESULTS_DIR"
for f in eval.csv train.csv gpu_temp.csv config.yaml commit.txt command.txt machine.txt pip.txt; do
  [ -e "$RUN/$f" ] && cp "$RUN/$f" "$RESULTS_DIR/"
done
cp "$RUN/.hydra/overrides.yaml" "$RESULTS_DIR/overrides.yaml" 2>/dev/null
cp "$RUN/plots/curves.png" "$RESULTS_DIR/curves.png" 2>/dev/null
tail -n 100 "$RUN/train.log" > "$RESULTS_DIR/train_log_tail.txt"
FINAL=$("$PY" -c "import pandas as p; d=p.read_csv('$RUN/eval.csv'); print(f'{100*d.episode_success.iloc[-1]:.1f}% at {int(d.step.iloc[-1])}')" 2>/dev/null || echo "no eval")
STATUS=$([ "$RC" = 0 ] && echo "" || echo "FAILED (EXIT $RC): ")
git add "$RESULTS_DIR"
git commit -q -m "${STATUS}${ARM} seed ${SEED} (runpod): ${FINAL}

Pod ${RUNPOD_POD_ID:-?}, $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1). Command in command.txt." \
  || fail "git commit"
for i in 1 2 3; do git push -q origin "$BRANCH" && break || { [ $i = 3 ] && fail "git push"; sleep 30; }; done
[ "$FAILED" = 0 ] && log "results pushed to $BRANCH"

# ---- 3. checkpoints -> release asset -------------------------------------------------------------
if [ -d "$RUN/models" ] && ls "$RUN/models"/*.pt > /dev/null 2>&1; then
  TAR=$WORK/models_${NAME}.tar
  tar -C "$RUN" -cf "$TAR" models
  API=https://api.github.com/repos/$GH_REPO
  AUTH=(-H "Authorization: Bearer $GH_TOKEN" -H "Accept: application/vnd.github+json")
  BODY=$("$PY" -c "import json; print(json.dumps(dict(tag_name='$TAG', target_commitish='$BRANCH', name='Checkpoints: $ARM seed $SEED (runpod)', body='models/ of run $NAME (agent_*.pt, disc_*.pt). Results on branch $BRANCH.')))")
  REL=$(curl -fsS "${AUTH[@]}" -X POST "$API/releases" -d "$BODY" \
        || curl -fsS "${AUTH[@]}" "$API/releases/tags/$TAG")
  UP=$(echo "$REL" | "$PY" -c "import json,sys; print(json.load(sys.stdin)['upload_url'].split('{')[0])" 2>/dev/null)
  if [ -n "$UP" ] && curl -fsS "${AUTH[@]}" -H "Content-Type: application/x-tar" --retry 3 \
       -X POST --upload-file "$TAR" "$UP?name=$(basename "$TAR")" > /dev/null; then
    log "checkpoints uploaded: release $TAG, $(basename "$TAR") ($(du -h "$TAR" | cut -f1))"
  else
    fail "checkpoint upload"
  fi
else
  fail "no checkpoints in $RUN/models"
fi

# ---- 4. delete the pod ---------------------------------------------------------------------------
log "done (FAILED=$FAILED)"
finish
