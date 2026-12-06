# Running DEMO3 on Runpod

This lets anyone on the project run the same training jobs on rented Runpod GPUs instead of a laptop. Two tasks are supported:

| Task | Conda env | Branch to check out | Demo file |
|---|---|---|---|
| `maniskill`: `ms-stack-cube-semi` (the sampler arms; arm 3 adaptive) | `demo3` | `exp/stage-sampler` (or `main` for plain DEMO3) | `authors-teacher/stack-cube-rgb-25.pkl` (md5 `9d2bc201…`) |
| `dvrk`: `surrol-peg-transfer-semi` (simulated dVRK Peg Transfer) | `demo3-dvrk` | `dvrk` | `surrol/peg-transfer-rgb-25.pkl` (md5 `47c8959d…`) |

The envs are pinned to the exact pip versions of the laptops that produced the existing results (`requirements-demo3*.txt`, Python 3.10, PyTorch 2.14.1 + CUDA 13.0). The training code and command don't change. Only the wrapper does: no `systemd-inhibit`, because a pod never sleeps.

> **Status:** used on 2026-12-06 for the dVRK runs on 8 RTX 4090 Secure pods: setup, tests and smoke test passed. The ManiSkill path (`setup.sh maniskill`) hasn't run on a pod yet, so run the smoke test (step 4) first.
>
> **Lessons from that run:**
> - Pods often have only about 14–16 usable CPU cores, so a 4090 trains at about laptop speed. Runpod's speedup comes from running many pods in parallel.
> - On network storage, starting a run takes about 6 minutes, so allow at least 20 minutes before treating it as stalled.
> - The Runpod image ships `systemd-inhibit` without systemd, so don't use it there.

**Comparability:** a Runpod GPU is a different machine. Within one experiment, keep each comparison on one GPU type: every seed of every arm on the same pod type, or at least whole seed pairs. Record the GPU in the results commit, as for laptop runs.

## 1. Create the pod (Runpod console → Pods → Deploy)

- **GPU:** one per run, with **at least 16 vCPUs**. Both tasks run 16 environments, and SurRoL's simulators run on the CPU.
- **CUDA:** under Filters → CUDA version, choose **13.0 or newer**.
- **Template:** any Ubuntu 22.04 template with SSH (for example "Runpod PyTorch"). The setup builds its own env.
- **Environment variable:** `NVIDIA_DRIVER_CAPABILITIES=all`. **This is required.** Without it there's no Vulkan, so ManiSkill can't render, and no EGL, so SurRoL falls back to the CPU.
- **Disk:** container disk **40 GB**, which holds the conda envs. Volume `/workspace`: 80 GB, which holds code, demos, checkpoints and logs. `setup.sh` puts the envs on the container disk on purpose: `/workspace` is often network storage, where the install took over 85 minutes instead of about 10.
- **SSH:** add your public key in Runpod settings and expose TCP port 22. Take the IP and port from the pod's **Connect** tab.

## 2. Copy the code and demos (from your laptop; the repo is private, so no token goes on the pod)

```bash
P=<port>; H=root@<pod-ip>; BR=exp/stage-sampler        # or dvrk
git -C ~/Documents/demo3/repo bundle create /tmp/demo3.bundle $BR
ssh -p $P $H mkdir -p /workspace/demo3/demos/authors-teacher /workspace/demo3/demos/surrol
scp -P $P /tmp/demo3.bundle $H:/workspace/
ssh -p $P $H git clone -b $BR /workspace/demo3.bundle /workspace/demo3/repo
# ManiSkill demos:
scp -P $P ~/Documents/demo3/demos/authors-teacher/stack-cube-rgb-25.pkl $H:/workspace/demo3/demos/authors-teacher/
# dVRK demos (the state file is only needed by the CPU tests):
scp -P $P ~/Documents/demo3/demos/surrol/peg-transfer-{rgb,state}-25.pkl $H:/workspace/demo3/demos/surrol/
```

The bundle must contain `runpod/`. Once this PR is merged into the branch, it will.

## 3. Set up and check (about 15 min)

On the pod:

```bash
bash /workspace/demo3/repo/runpod/setup.sh maniskill      # or: dvrk
```

Check three things in the output:
- CUDA shows `True` and the GPU name.
- `RENDER_OK`: for dVRK, `GL_RENDERER` must also name the NVIDIA GPU.
- The CPU test line passes.

## 4. Smoke test (once per pod type)

Run a short job and check that it ends with `EXIT 0` and that `eval.csv` has rows:

```bash
cd /workspace/demo3/repo
TASK=maniskill SEED=1 SAMPLER=fixed bash runpod/launch.sh smoke_runpod 20000 pretrain.n_epochs=2000
tail -f ~/Documents/demo3/runs/smoke_runpod/train.log
```

On the `dvrk` branch, use `scripts/smoke_sampler_dvrk.sh runpod` instead. It runs the full pass/fail checks.

## 5. Real runs

One run per pod. They're detached, so you can close the terminal:

```bash
cd /workspace/demo3/repo
TASK=maniskill SEED=3 SAMPLER=adaptive bash runpod/launch.sh adaptive_seed3_runpod
```

Within about 5 minutes, check that a `BC_L` line appears. If none does, it's the cold-GPU stall: kill the run, rename its directory and relaunch.

On `dvrk`, `SEEDS=2 LABEL=runpod bash scripts/dvrk_queue.sh` runs uniform and then fixed for that seed.

## 6. Results back, then stop the pod

```bash
rsync -av -e "ssh -p $P" --exclude 'models/' $H:/workspace/demo3/runs/<run-name> ~/Documents/demo3/runs/
```

Drop `--exclude 'models/'` to keep the checkpoints. The 200-episode test needs `models/agent_300000.pt`.

Then commit the results as the run guide says, and **Terminate** the pod. A stopped pod with a volume still costs money.
