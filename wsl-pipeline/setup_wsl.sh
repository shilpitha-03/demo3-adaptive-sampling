#!/usr/bin/env bash
# DEMO3 (arXiv 2503.01837) environment setup for WSL2 Ubuntu 22.04 + RTX 50-series (Blackwell, needs torch cu128).
# Idempotent: safe to re-run. Run inside WSL from the repo root:
#   bash wsl-pipeline/setup_wsl.sh
# Patches the DEMO3 source of the repo this folder lives in; outside that repo it clones
# upstream DEMO3 into /root/demo3 instead. Override with REPO_DIR=...
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
if [[ -z "${REPO_DIR:-}" ]]; then
  if [[ -f "$HERE/../demo3/train.py" ]]; then REPO_DIR="$(cd "$HERE/.." && pwd)"; else REPO_DIR=/root/demo3; fi
fi
echo ">>> DEMO3 source: $REPO_DIR"
ENV_DIR=${ENV_DIR:-/root/envs}
TORCH_INDEX=https://download.pytorch.org/whl/cu128
TORCH_PKGS="torch==2.11.0 torchvision==0.26.0"

echo ">>> apt packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends build-essential git curl wget ca-certificates unzip \
  python3-dev ffmpeg cmake swig patchelf xvfb libglib2.0-0 libgl1 libegl1 libgles2 libglu1-mesa libglew-dev \
  libosmesa6 libosmesa6-dev libvulkan1 mesa-vulkan-drivers vulkan-tools >/dev/null

echo ">>> uv"
if ! command -v uv >/dev/null; then curl -LsSf https://astral.sh/uv/install.sh | sh; fi
export PATH="$HOME/.local/bin:$PATH"

echo ">>> repo"
if [ ! -d "$REPO_DIR/.git" ]; then git clone https://github.com/adrialopezescoriza/demo3.git "$REPO_DIR"; fi
# Patch: Ensemble keeps a meta-device template module; torch>=2.5 refuses .to() on meta tensors.
python3 - "$REPO_DIR/demo3/common/layers.py" <<'PY'
import sys, re
p = sys.argv[1]; raw = open(p, newline="").read()
crlf = "\r\n" in raw; s = raw.replace("\r\n", "\n")  # Windows checkouts use CRLF
if "_apply(self, fn" not in s:
    anchor = '    def __repr__(self):\n        return "Vectorized " + self._repr'
    patch = '''    def _apply(self, fn, *args, **kwargs):
        # Template `self.module` lives on the meta device (params swapped in at call time).
        # Newer PyTorch refuses .to()/.cuda() on meta tensors, so skip it.
        module = self._modules.pop("module")
        try:
            super()._apply(fn, *args, **kwargs)
        finally:
            self._modules["module"] = module
        return self

'''
    assert anchor in s, "layers.py changed upstream; patch manually"
    s = s.replace(anchor, patch + anchor, 1)
    open(p, "w", newline="").write(s.replace("\n", "\r\n") if crlf else s); print("patched layers.py")
else:
    print("layers.py already patched")
PY

# Patch: upstream hard-codes MUJOCO_GL=egl; WSL has no NVIDIA EGL device, so let the caller choose.
sed -i 's/^os.environ\["MUJOCO_GL"\] = "egl"/os.environ.setdefault("MUJOCO_GL", "egl")/' \
  "$REPO_DIR/demo3/train.py" "$REPO_DIR/demo3/evaluate.py"

# Patches: warm start (+resume_from/+resume_step) and per-env info split for demo saving; see scripts/patch_repo.py
python3 "$(dirname "$0")/scripts/patch_repo.py" "$REPO_DIR"

COMMON="absl-py==2.1.0 glfw==2.7.0 imageio==2.34.1 imageio-ffmpeg==0.4.9 h5py==3.11.0 hydra-core==1.3.2 \
  hydra-submitit-launcher==1.2.0 submitit==1.5.1 omegaconf==2.3.0 moviepy==1.0.3 tensordict==0.14.3 torchrl==0.14.1 \
  kornia==0.7.2 termcolor==2.4.0 tqdm==4.66.4 pandas==2.0.3 wandb matplotlib==3.7.5 seaborn==0.13.2 gpustat==1.1.1 \
  gymnasium==0.29.1"

mkenv () {  # name, extra pip args...
  local name=$1; shift
  if [ ! -x "$ENV_DIR/$name/bin/python" ]; then uv venv -q --python 3.10 "$ENV_DIR/$name"; fi
  local py="$ENV_DIR/$name/bin/python"
  uv pip install -q --python "$py" $TORCH_PKGS --index-url "$TORCH_INDEX"
  uv pip install -q --python "$py" $COMMON "$@"
}

echo ">>> env demo3 (ManiSkill3 + Meta-World)"
mkenv demo3 mujoco==2.3.7 numpy==1.24.4 \
  "mani-skill @ git+https://github.com/haosulab/ManiSkill.git@0de43f1f5e10dabd860baacbcbd10ab443e998b1" \
  "metaworld @ git+https://github.com/Farama-Foundation/Metaworld.git@c822f28f582ba1ad49eb5dcf61016566f28003ba"
# mani-skill may drag in a newer numpy/gymnasium; re-pin
uv pip install -q --python "$ENV_DIR/demo3/bin/python" numpy==1.24.4 gymnasium==0.29.1 mujoco==2.3.7

echo ">>> env demo3-robosuite"
mkenv demo3-robosuite mujoco==3.1.5 numpy==1.26.4 robosuite==1.4.1

echo ">>> done. Envs in $ENV_DIR, repo in $REPO_DIR"
