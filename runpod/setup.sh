#!/usr/bin/env bash
# Set up a Runpod GPU pod for DEMO3 runs. Run once per pod, as root, from the repo checkout:
#   bash runpod/setup.sh maniskill     # env demo3       (ms-stack-cube-semi, sampler arms 1-3)
#   bash runpod/setup.sh dvrk          # env demo3-dvrk  (surrol-peg-transfer-semi; needs branch dvrk)
# Expects the repo at /workspace/demo3/repo (or /workspace/demo3/dvrk for dvrk) and the demo
# pickle uploaded to /workspace/demo3/demos/... (see runpod/README.md). Code, demos and runs live
# on the /workspace volume (~/Documents/demo3 -> /workspace/demo3). The conda envs go on the
# container's local disk (CONDA_DIR, default /opt/miniforge3; ~/miniforge3 -> it): on many pods
# /workspace is network storage, where installing ~5 GB of small files took 85+ min instead of
# ~10, and starting 16 simulators from it took ~6 min. Pod template needs
# NVIDIA_DRIVER_CAPABILITIES=all (GPU rendering) and a container disk of >= 40 GB.
set -euo pipefail
TASK=${1:?usage: bash runpod/setup.sh maniskill|dvrk}
W=/workspace
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
HERE=$REPO/runpod
SURROL_COMMIT=a903fa6de40b41e1cad12ddd2d4a6758ec78e817
CONDA_DIR=${CONDA_DIR:-/opt/miniforge3}
case $TASK in
  maniskill) ENV=demo3; DEMO=$W/demo3/demos/authors-teacher/stack-cube-rgb-25.pkl
             DEMO_MD5=9d2bc201b109bfb856bbd6cac1f4d81c ;;
  dvrk)      ENV=demo3-dvrk; DEMO=$W/demo3/demos/surrol/peg-transfer-rgb-25.pkl
             DEMO_MD5=47c8959d49288e612a7ab5abb0fabfbf
             [ -f "$REPO/demo3/envs/surrol.py" ] || { echo "dvrk needs branch dvrk checked out"; exit 1; } ;;
  *) echo "task must be maniskill or dvrk"; exit 1 ;;
esac
say() { echo; echo "== $*"; }

say "checks"
echo "repo $REPO at $(git -C "$REPO" rev-parse --short HEAD) ($(git -C "$REPO" rev-parse --abbrev-ref HEAD))"
[ -f "$DEMO" ] || { echo "upload the demo pickle to $DEMO first"; exit 1; }
[ "$(md5sum < "$DEMO" | cut -d' ' -f1)" = $DEMO_MD5 ] || { echo "demo pickle md5 mismatch: $DEMO"; exit 1; }
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
echo "NVIDIA_DRIVER_CAPABILITIES=${NVIDIA_DRIVER_CAPABILITIES:-unset}   vCPUs: $(nproc)"
[ "${NVIDIA_DRIVER_CAPABILITIES:-}" = all ] || echo "WARNING: set NVIDIA_DRIVER_CAPABILITIES=all in the pod template"

say "system packages"
apt-get update -qq
apt-get install -y -qq --no-install-recommends git wget ca-certificates time tmux rsync \
  libegl1 libgl1 libglib2.0-0 libgomp1 libvulkan1 vulkan-tools > /dev/null
# Vulkan / EGL loaders need the NVIDIA ICD files; the container toolkit does not always add them
if [ ! -f /usr/share/vulkan/icd.d/nvidia_icd.json ] && [ ! -f /etc/vulkan/icd.d/nvidia_icd.json ]; then
  mkdir -p /usr/share/vulkan/icd.d
  printf '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3"}}\n' \
    > /usr/share/vulkan/icd.d/nvidia_icd.json
fi
if [ ! -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ]; then
  mkdir -p /usr/share/glvnd/egl_vendor.d
  printf '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}\n' \
    > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
fi

say "paths"
mkdir -p "$HOME/Documents" $W/demo3/runs
[ -e "$HOME/Documents/demo3" ] || ln -s $W/demo3 "$HOME/Documents/demo3"

say "miniforge in $CONDA_DIR + conda env $ENV (python 3.10, pinned like the laptops)"
if [ ! -x $CONDA_DIR/bin/conda ]; then
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/mf.sh
  bash /tmp/mf.sh -b -p $CONDA_DIR
fi
ln -sfn $CONDA_DIR "$HOME/miniforge3"
source $CONDA_DIR/etc/profile.d/conda.sh
if ! conda env list | grep -q "^demo3 "; then
  conda create -y -q -n demo3 python=3.10
  conda run -n demo3 pip install -q --extra-index-url https://download.pytorch.org/whl/cu130 \
    -r "$HERE/requirements-demo3.txt"
fi
if [ $TASK = dvrk ] && ! conda env list | grep -q "^demo3-dvrk "; then
  conda create -y -q --clone demo3 -n demo3-dvrk   # as on the laptops: demo3 + SurRoL, nothing upgraded
  conda run -n demo3-dvrk pip install -q -r "$HERE/requirements-demo3-dvrk.txt"
  [ -d $W/SurRoL ] || git clone -q https://github.com/med-air/SurRoL.git $W/SurRoL
  git -C $W/SurRoL checkout -q $SURROL_COMMIT
  conda run -n demo3-dvrk pip install -q --no-deps -e $W/SurRoL
fi
conda activate $ENV
export VK_DRIVER_FILES=$(ls /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json 2>/dev/null | head -1)
export VK_ICD_FILENAMES=$VK_DRIVER_FILES

say "CUDA"
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

cd "$REPO"
if [ $TASK = maniskill ]; then
  say "Vulkan + ManiSkill GPU sim and camera (StackCube, 2 envs)"
  vulkaninfo --summary 2>/dev/null | grep -E "deviceName" || echo "WARNING: vulkaninfo shows no device"
  python - <<'PY'
import gymnasium as gym, mani_skill.envs  # noqa
env = gym.make("StackCube-v1", obs_mode="rgbd", num_envs=2, sim_backend="gpu")
obs, _ = env.reset(seed=0); obs, *_ = env.step(env.action_space.sample())
rgb = obs["sensor_data"]["base_camera"]["rgb"]
print("RENDER_OK" if float(rgb.float().std()) > 1 else "RENDER_BLANK", tuple(rgb.shape))
PY
  say "CPU tests (stage sampler)"
  if [ -f tests/test_stage_sampler.py ]; then
    CUDA_VISIBLE_DEVICES="" python tests/test_stage_sampler.py 2>&1 | grep -E "FAIL|checks passed" || true
    echo "(the state-demo checks fail unless stack-cube-state-25.pkl is uploaded too)"
  fi
else
  say "SurRoL renders on the GPU (EGL)"
  python - <<'PY' 2>&1 | grep -E "GL_RENDERER|RENDER_OK|Traceback|Error" || true
import sys; sys.path.insert(0, "demo3")
from envs.tasks.surrol_stages import SurrolPegTransfer
e = SurrolPegTransfer(obs="rgb"); o, _ = e.reset(seed=0); e.step(e.oracle_action())
print("RENDER_OK", o["rgb_base"].shape, int(o["rgb_base"].std() > 5))
PY
  echo "(GL_RENDERER must name the NVIDIA GPU; llvmpipe/Mesa = CPU rendering: check the pod template)"
  say "CPU tests"
  CUDA_VISIBLE_DEVICES="" python tests/test_surrol_peg_transfer.py 2>&1 | grep -E "FAIL|checks passed"
fi

say "done: env $ENV ready. Start runs with runpod/launch.sh (see runpod/README.md)"
