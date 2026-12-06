#!/usr/bin/env bash
# Launch one detached training run on a Runpod pod (no systemd there, so no sleep inhibitor).
# The training command is the one in the run guides (RUN_BASELINE_SEEDS.md §8, RUN_ARM_SEEDS.md §5,
# experiments/arms_dvrk/README.md); only the wrapper differs.
#
# Usage (from the repo checkout):
#   TASK=maniskill SEED=1 [SAMPLER=fixed] bash runpod/launch.sh <run-name> [steps=300000] [extra hydra args]
#   TASK=dvrk      SEED=1  SAMPLER=uniform bash runpod/launch.sh <run-name> [steps] [extra hydra args]
# SAMPLER is passed only when set (branches without the stage sampler do not know the key).
# Output: ~/Documents/demo3/runs/<run-name>/ (train.log ends with "EXIT <code>").
set -euo pipefail
export NAME=${1:?run name}; export STEPS=${2:-300000}; shift $(( $# >= 2 ? 2 : 1 ))
export TASK=${TASK:?set TASK=maniskill or TASK=dvrk} SEED=${SEED:?set SEED}
export REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
export RUN=$HOME/Documents/demo3/runs/$NAME
case $TASK in
  maniskill) export ENV=demo3 DEMOS=$HOME/Documents/demo3/demos/authors-teacher/stack-cube-rgb-25.pkl
             export TASKARGS="task=ms-stack-cube-semi maniskill.ik_solver=pseudo_inverse" ;;
  dvrk)      export ENV=demo3-dvrk DEMOS=$HOME/Documents/demo3/demos/surrol/peg-transfer-rgb-25.pkl
             export TASKARGS="task=surrol-peg-transfer-semi" ;;
  *) echo "TASK must be maniskill or dvrk" >&2; exit 1 ;;
esac
export EXTRA="${SAMPLER:+sampler=$SAMPLER} $*"
[ -e "$RUN/train.log" ] && { echo "refusing to overwrite $RUN" >&2; exit 1; }
pgrep -f "demo3/train.py" > /dev/null && { echo "another demo3/train.py is running (one run per GPU)" >&2; exit 1; }
mkdir -p "$RUN" && git -C "$REPO" rev-parse HEAD > "$RUN/commit.txt"

setsid nohup bash -c '
  source $HOME/miniforge3/etc/profile.d/conda.sh && conda activate $ENV
  export VK_DRIVER_FILES=$(ls /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json 2>/dev/null | head -1)
  export VK_ICD_FILENAMES=$VK_DRIVER_FILES CUDA_VISIBLE_DEVICES=0
  cd "$REPO"
  nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,memory.used,utilization.gpu \
    --format=csv -l 60 > "$RUN/gpu_temp.csv" &
  GPU_LOG=$!
  /usr/bin/time -v python -u demo3/train.py \
    $TASKARGS obs=rgb steps=$STEPS buffer_size=150000 n_demos=25 \
    demo_path=$DEMOS use_learned_reward=true \
    eval_freq=5000 eval_episodes=32 save_freq=50000 log_in_run_dir=true \
    seed=$SEED save_csv=true exp_name=$NAME \
    hydra.run.dir=$RUN $EXTRA \
    > "$RUN/train.log" 2>&1
  echo "EXIT $?" >> "$RUN/train.log"
  kill $GPU_LOG
  cp "$RUN/.hydra/config.yaml" "$RUN/config.yaml"
' > "$RUN/launch.log" 2>&1 < /dev/null &
echo "launched $NAME ($TASK, seed $SEED${SAMPLER:+, sampler $SAMPLER}) -> $RUN"
echo "check within ~5 min: grep BC_L $RUN/train.log   (none = cold-GPU stall: kill, rename dir, relaunch)"
