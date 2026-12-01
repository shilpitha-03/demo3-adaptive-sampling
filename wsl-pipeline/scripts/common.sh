#!/usr/bin/env bash
# Shared config for DEMO3 paper reproduction (arXiv 2503.01837). Sourced by the other scripts.
# Everything runs inside WSL2 Ubuntu-22.04.

# DEMO3 source tree: the repo this folder lives in (demo3-adaptive-sampling), or else a standalone
# upstream clone at /root/demo3. Override with REPO_DIR=...
_PIPELINE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${REPO_DIR:-}" ]]; then
  if [[ -f "$_PIPELINE_ROOT/../demo3/train.py" ]]; then REPO_DIR="$(cd "$_PIPELINE_ROOT/.." && pwd)"
  else REPO_DIR=/root/demo3; fi
fi
ENV_DIR=${ENV_DIR:-/root/envs}
WORK_ROOT=${WORK_ROOT:-/root/demo3-runs}       # logs, demos, expert checkpoints (ext4, fast)
DEMO_DIR=${DEMO_DIR:-$WORK_ROOT/demos}
export WANDB_SILENT=true
export PYTHONUNBUFFERED=1   # write log lines immediately (otherwise ~8 KB chunks when redirected to a file)
# WSL: CUDA driver libs live here; SAPIEN/PhysX dlopens the unversioned libcuda.so
export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

# ---- The 16 paper tasks (Table 4 demo counts, Table 1 interaction budgets) ----
# task-key (without reward suffix) : n_demos : env steps
declare -A N_DEMOS=(
  # ManiSkill3 manipulation, 500k
  [ms-peg-insertion]=100 [ms-pick-place]=100 [ms-stack-cube]=25 [ms-poke-cube]=5 [ms-lift-peg-upright]=5
  # Meta-World, 500k
  [mw-assembly]=5 [mw-peg-insert-side]=5 [mw-stick-push]=5 [mw-stick-pull]=5 [mw-pick-place]=5
  # ManiSkill3 humanoids, 100k
  [ms-humanoid-place-apple]=5 [ms-humanoid-transport-box]=5
  # Robosuite, 100k
  [robosuite-lift]=5 [robosuite-door]=10 [robosuite-pick-place-can]=10 [robosuite-stack]=20
)
declare -A STEPS=(
  [ms-peg-insertion]=500000 [ms-pick-place]=500000 [ms-stack-cube]=500000 [ms-poke-cube]=500000 [ms-lift-peg-upright]=500000
  [mw-assembly]=500000 [mw-peg-insert-side]=500000 [mw-stick-push]=500000 [mw-stick-pull]=500000 [mw-pick-place]=500000
  [ms-humanoid-place-apple]=100000 [ms-humanoid-transport-box]=100000
  [robosuite-lift]=100000 [robosuite-door]=100000 [robosuite-pick-place-can]=100000 [robosuite-stack]=100000
)
DOMAIN_MS="ms-peg-insertion ms-pick-place ms-stack-cube ms-poke-cube ms-lift-peg-upright"
DOMAIN_MW="mw-assembly mw-peg-insert-side mw-stick-push mw-stick-pull mw-pick-place"
DOMAIN_HUMANOID="ms-humanoid-place-apple ms-humanoid-transport-box"
DOMAIN_ROBOSUITE="robosuite-lift robosuite-door robosuite-pick-place-can robosuite-stack"
ALL_TASKS="$DOMAIN_MS $DOMAIN_MW $DOMAIN_HUMANOID $DOMAIN_ROBOSUITE"

# Paper: replay capacity 300k. That doesn't fit in WSL's default ~15 GB RAM:
#   ManiSkill/Robosuite: two 128x128 RGB frames ~ 98 KB/step  -> default 150k (~15 GB)
#   Meta-World: one 224x224 RGB frame ~ 150 KB/step           -> default 60k  (~9 GB)
# Set BUFFER_SIZE=300000 if you have the RAM.
buffer_size_for () {
  if [[ -n "${BUFFER_SIZE:-}" ]]; then echo "$BUFFER_SIZE"; return; fi
  case "$1" in mw-*) echo 60000 ;; *) echo 150000 ;; esac
}

python_for () {  # task-key -> python binary (Robosuite needs its own env: mujoco 3.1.5)
  case "$1" in
    robosuite-*) echo "$ENV_DIR/demo3-robosuite/bin/python" ;;
    *)           echo "$ENV_DIR/demo3/bin/python" ;;
  esac
}

set_gl_for () {  # WSL has no NVIDIA EGL device: MuJoCo 2.3.7 (Meta-World) needs CPU OSMesa there.
  case "$1" in
    mw-*) export MUJOCO_GL=${MUJOCO_GL:-osmesa} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-osmesa} ;;
    *)    export MUJOCO_GL=${MUJOCO_GL:-egl} ;;
  esac
}

check_task () {
  [[ -n "${N_DEMOS[$1]:-}" ]] || { echo "Unknown task '$1'. Choose from: $ALL_TASKS" >&2; exit 1; }
  set_gl_for "$1"
}

dense_task () {  # dense-reward task name: ManiSkill keys have no suffix, the others use -dense
  case "$1" in ms-*) echo "$1" ;; *) echo "$1-dense" ;; esac
}

demo_file () {  # task-key -> expected demo pickle
  echo "$DEMO_DIR/$1-semi_trajectories_${N_DEMOS[$1]}.pkl"
}
