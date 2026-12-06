# RunPod runs (arm 3: 5 seeds)

Branch `cloud/runpod` = `exp/stage-sampler` + this folder. `demo3/` is identical to `exp/stage-sampler`; each run records this in `commit.txt`.

| File | Runs on | What it does |
|---|---|---|
| `launch_pod.sh <arm> <seed> [COMMUNITY\|SECURE]` | laptop | Creates one on-demand pod: RTX 4090, CUDA ≥ 13.0 driver, 60 GB disk, env `GH_TOKEN`/`ARM`/`SEED`/`NVIDIA_DRIVER_CAPABILITIES=all`. The start command fetches `pod_start.sh` and keeps the image's sshd running. |
| `pod_start.sh` | pod | Clones `cloud/runpod` with `GH_TOKEN`, then `exec run_seed.sh $ARM $SEED`. |
| `bootstrap.sh` | pod | Sets up the pod: apt Vulkan/EGL libs, NVIDIA ICD, Miniconda python 3.10.22, the 146 pinned packages of the laptop env (`requirements.lock`, checked for an exact match), the demo from release `demos-v1` (sha256 checked), then `render_check.py`. Prints `BOOTSTRAP OK` or `BOOTSTRAP FAIL: ...`. |
| `render_check.py` | pod | `vulkaninfo` must list the NVIDIA GPU (checked in bootstrap). A StackCube RGB env must reset and step with non-blank images. |
| `run_seed.sh <arm> <seed>` | pod | The laptop launcher (same 300k command; arm 3 adds `sampler=adaptive stage_sampler.success_share=floor stage_sampler.lam=0 stage_sampler.eps=0.05 stage_sampler.window=64`). Then: results → branch `results/runpod-<arm>-seed<N>` (`results/<arm>/seed<N>_runpod/`), `models/` → release `ckpt-<arm>-seed<N>-runpod`, and the pod deletes itself, after a 30-min pause if anything failed. |
| `watch_pods.sh` | laptop | Hourly: logs `demo3-*` pods and the balance, and deletes any `demo3-*` pod older than 10 h. |
| `requirements.lock` | — | `pip list --format=freeze` of the laptop's demo3 env (its own site-packages only), all from PyPI. |

Secrets come only from pod env vars (`GH_TOKEN`). git authenticates with a credential helper that reads the variable at call time, so the token is never written to disk or into the repo. RunPod's pod-scoped key handles the self-delete.

```bash
source $HOME/.secrets/demo3.env && bash cloud/launch_pod.sh adaptive 1
runpodctl pod logs <pod-id>          # bootstrap + train.log stream
```
