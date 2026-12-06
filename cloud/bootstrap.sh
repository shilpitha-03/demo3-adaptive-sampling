#!/usr/bin/env bash
# Set up a fresh RunPod GPU pod for DEMO3 training. Run as root from the repo clone:
#     bash cloud/bootstrap.sh
# Needs GH_TOKEN (pod env var) to download the demo release asset. Never prints it.
# Fails loudly (non-zero exit, "BOOTSTRAP FAIL: ...") on any problem; prints "BOOTSTRAP OK" at the end.
set -euo pipefail

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
GH_REPO=shilpitha-03/demo3-adaptive-sampling
DEMO_TAG=demos-v1
DEMO_NAME=stack-cube-rgb-25.pkl
DEMO_SHA256=a3327529e83ab3bb5e1ddd0f07d5680c5d610cda558266ca5b1b15f47e1892cb
WORK=${WORK:-/root/work}
DEMO_DIR=$WORK/demos
CONDA_DIR=${CONDA_DIR:-/root/miniconda3}
ENV_NAME=demo3
ICD=/etc/vulkan/icd.d/nvidia_icd.json

log() { echo "[bootstrap $(date -u +%H:%M:%S)] $*"; }
die() { echo "[bootstrap $(date -u +%H:%M:%S)] BOOTSTRAP FAIL: $*" >&2; exit 1; }
trap 'die "command failed at line $LINENO: $BASH_COMMAND"' ERR
: "${GH_TOKEN:?BOOTSTRAP FAIL: GH_TOKEN is not set (pass it as a pod env var)}"
mkdir -p "$WORK" "$DEMO_DIR"

log "host: $(hostname), pod ${RUNPOD_POD_ID:-?}, $(nproc) CPUs"
log "memory limit: $(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo n/a), MemTotal: $(awk '/MemTotal/ {printf "%.0f GB", $2/1e6}' /proc/meminfo)"
log "disk: $(df -h / | awk 'NR==2 {print $4 " free of " $2}')"
log "CUDA diagnostics"
NVSMI_RC=0; NVSMI_OUT=$(nvidia-smi 2>&1) || NVSMI_RC=$?
echo "$NVSMI_OUT" | sed 's/^/    /'
log "nvidia-smi exit code: $NVSMI_RC"
cat /proc/driver/nvidia/version 2>&1 | sed 's/^/    /' || true
ls -l /dev/nvidia* 2>&1 | sed 's/^/    /' || true
if [ -e /dev/nvidia-uvm ]; then log "/dev/nvidia-uvm present (nvidia_uvm loaded)"; UVM=1
else log "/dev/nvidia-uvm MISSING (nvidia_uvm not loaded on the host)"; UVM=0; fi
log "CUDA / library env:"
env | grep -i -E "cuda|ld_library" | grep -v -i -E "token|key|secret|pass" | sort | sed 's/^/    /' || true
[ "$NVSMI_RC" = 0 ] && [ "$UVM" = 1 ] || die "BAD HOST: nvidia-smi exit $NVSMI_RC, /dev/nvidia-uvm present=$UVM"

log "NVIDIA_DRIVER_CAPABILITIES=${NVIDIA_DRIVER_CAPABILITIES:-unset}"
[ -n "${RUNPOD_API_KEY:-}" ] && log "pod-scoped RUNPOD_API_KEY present (self-delete possible)" \
  || log "WARNING: no RUNPOD_API_KEY in the pod env; self-delete will fail"

# ---- 1. system packages (Vulkan loader + tools, EGL/GLVND, X ext, GNU time) ------------------------
log "apt install"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq libvulkan1 vulkan-tools libegl1 libglvnd0 libxext6 libgl1 libglib2.0-0t64 time git curl ca-certificates > /dev/null

# ---- 2. Vulkan ICD for the NVIDIA driver ----------------------------------------------------------
mkdir -p /etc/vulkan/icd.d /usr/share/vulkan/icd.d
if [ ! -s "$ICD" ]; then
  if [ -s /usr/share/vulkan/icd.d/nvidia_icd.json ] && [ ! -L /usr/share/vulkan/icd.d/nvidia_icd.json ]; then
    cp /usr/share/vulkan/icd.d/nvidia_icd.json "$ICD"
  else  # the driver's standard ICD manifest
    cat > "$ICD" <<'EOF'
{
    "file_format_version" : "1.0.0",
    "ICD": {
        "library_path": "libGLX_nvidia.so.0",
        "api_version" : "1.3"
    }
}
EOF
    log "wrote $ICD (none was provided by the container runtime)"
  fi
fi
ln -sf "$ICD" /usr/share/vulkan/icd.d/nvidia_icd.json
export VK_ICD_FILENAMES=$ICD
ldconfig -p | grep libGLX_nvidia.so.0 > /dev/null \
  || die "libGLX_nvidia.so.0 missing: the pod needs NVIDIA_DRIVER_CAPABILITIES=all (graphics libs)"
vulkaninfo --summary > "$WORK/vulkaninfo.txt" 2>&1 || true
grep -E "deviceName|driverName" "$WORK/vulkaninfo.txt" | sed 's/^/    /' || true
grep -E "deviceName" "$WORK/vulkaninfo.txt" | grep -i nvidia > /dev/null \
  || die "vulkaninfo does not list the NVIDIA GPU (see $WORK/vulkaninfo.txt)"

# ---- 3. Miniconda + python 3.10 env with the laptop's exact package versions -----------------------
if [ ! -x "$CONDA_DIR/bin/conda" ]; then
  log "install Miniconda"
  curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o /tmp/miniconda.sh
  bash /tmp/miniconda.sh -b -p "$CONDA_DIR" > /dev/null
fi
PY=$CONDA_DIR/envs/$ENV_NAME/bin/python
if [ ! -x "$PY" ]; then
  log "create env $ENV_NAME (python 3.10.22, conda-forge)"
  "$CONDA_DIR/bin/conda" create -y -q -n "$ENV_NAME" --override-channels -c conda-forge python=3.10.22 > /dev/null
fi
unset PYTHONPATH
log "pip install (146 pinned packages, --no-deps)"
"$PY" -m pip install -q --no-input pip==24.0 setuptools==84.0.0 wheel==0.48.0
"$PY" -m pip install -q --no-input --no-deps -r "$REPO_DIR/cloud/requirements.lock"  # PyPI, like the laptop
# installed set must equal the lock file exactly
"$PY" -m pip list --format=freeze --path "$CONDA_DIR/envs/$ENV_NAME/lib/python3.10/site-packages" \
  | grep -vE "^(pip|setuptools|wheel)==" | sort -f > "$WORK/pip_installed.txt"
grep -v "^#" "$REPO_DIR/cloud/requirements.lock" | sort -f > "$WORK/pip_lock.txt"
if ! diff -q "$WORK/pip_lock.txt" "$WORK/pip_installed.txt" > /dev/null; then
  diff "$WORK/pip_lock.txt" "$WORK/pip_installed.txt" | head -20
  die "installed packages differ from cloud/requirements.lock"
fi
# ---- 3b. torch CUDA check (diagnostics printed at the top) (fallback: drop the image's CUDA env vars) --------
cuda_check() {
  "$PY" - <<'EOF'
import torch
ok = torch.cuda.is_available()
print("    torch.cuda.is_available():", ok, "| device count:", torch.cuda.device_count())
assert ok
x = torch.randn(256, 256, device="cuda"); assert torch.isfinite(x @ x).all()
print("    CUDA OK:", torch.cuda.get_device_name(0), "| torch.version.cuda", torch.version.cuda)
EOF
}
CUDA_ENV_VARS="LD_LIBRARY_PATH LIBRARY_PATH CUDA_HOME CUDA_PATH CUDA_VERSION CUDA_ROOT CUDNN_VERSION NV_CUDA_LIB_VERSION NV_LIBCUBLAS_VERSION NV_LIBNCCL_PACKAGE_VERSION NV_CUDA_CUDART_VERSION"
if cuda_check; then
  log "torch CUDA check OK with the image's env"
else
  log "torch CUDA check FAILED with the image's env; retrying with $CUDA_ENV_VARS unset"
  for v in $CUDA_ENV_VARS; do unset "$v"; done
  if cuda_check; then
    log "torch CUDA check OK after unsetting the CUDA env vars (run_seed.sh will unset them too)"
    echo "$CUDA_ENV_VARS" > "$WORK/.unset_cuda_env"
  else
    die "GOOD HOST CUDA FAIL: nvidia-smi and /dev/nvidia-uvm OK, but torch still sees no GPU"
  fi
fi

"$PY" - <<'EOF' || die "package versions check failed"
import torch, mani_skill, tensordict, torchrl, gymnasium, sapien, sys
v = (torch.__version__, mani_skill.__version__, tensordict.__version__, torchrl.__version__,
     gymnasium.__version__, sapien.__version__, sys.version.split()[0])
want = ("2.14.1+cu130", "3.0.1", "0.6.2", "0.6.0", "1.4.0", "3.0.3", "3.10.22")
print("    torch, mani_skill, tensordict, torchrl, gymnasium, sapien, python:", *v)
assert v == want, f"expected {want}"
EOF


# ---- 4. repo (already cloned with GH_TOKEN by cloud/pod_start.sh) and demo ------------------------
git -C "$REPO_DIR" rev-parse HEAD > /dev/null || die "$REPO_DIR is not a git clone"
log "repo at $(git -C "$REPO_DIR" rev-parse --short HEAD) ($(git -C "$REPO_DIR" rev-parse --abbrev-ref HEAD))"
DEMO=$DEMO_DIR/$DEMO_NAME
if [ ! -s "$DEMO" ] || [ "$(sha256sum "$DEMO" | cut -d' ' -f1)" != "$DEMO_SHA256" ]; then
  log "download $DEMO_NAME from release $DEMO_TAG"
  ASSET_URL=$(curl -fsSL -H "Authorization: Bearer $GH_TOKEN" -H "Accept: application/vnd.github+json" \
      "https://api.github.com/repos/$GH_REPO/releases/tags/$DEMO_TAG" \
    | "$PY" -c "import json,sys; print(next(a['url'] for a in json.load(sys.stdin)['assets'] if a['name']=='$DEMO_NAME'))")
  curl -fsSL -H "Authorization: Bearer $GH_TOKEN" -H "Accept: application/octet-stream" "$ASSET_URL" -o "$DEMO"
fi
GOT=$(sha256sum "$DEMO" | cut -d' ' -f1)
[ "$GOT" = "$DEMO_SHA256" ] || die "demo sha256 $GOT != $DEMO_SHA256"
log "demo sha256 OK ($DEMO_SHA256)"

# ---- 5. render check: StackCube RGB must reset/step with non-zero images ---------------------------
log "render check"
(cd "$WORK" && "$PY" "$REPO_DIR/cloud/render_check.py") || die "render check failed"
# ---- 6. runpodctl for the pod's self-delete (normally preinstalled in RunPod images) -------------
if ! command -v runpodctl > /dev/null; then
  log "install runpodctl v3.1.1"
  curl -fsSL https://github.com/runpod/runpodctl/releases/download/v3.1.1/runpodctl-linux-amd64 -o /usr/local/bin/runpodctl
  echo "$(curl -fsSL https://github.com/runpod/runpodctl/releases/download/v3.1.1/checksums_3.1.1_sha256.txt \
        | awk '$2=="runpodctl-linux-amd64" {print $1}')  /usr/local/bin/runpodctl" | sha256sum -c - > /dev/null \
    || die "runpodctl checksum"
  chmod +x /usr/local/bin/runpodctl
fi
log "runpodctl: $(runpodctl version 2>/dev/null | head -1)"
touch "$WORK/.bootstrap_ok"
log "BOOTSTRAP OK"
