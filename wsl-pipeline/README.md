# DEMO3 reproduction — arXiv 2503.01837

*Multi-Stage Manipulation with Demonstration-Augmented Reward, Policy, and World Model Learning* (López Escoriza et al., ICML 2025).
Official code: https://github.com/adrialopezescoriza/demo3 (built on TD-MPC2).

## Using this folder inside demo3-adaptive-sampling

These scripts run the DEMO3 source in the repo root (`../demo3`, with the ManiSkill 3.0.1 port).
Outside this repo they fall back to an upstream clone at `/root/demo3`. Override with `REPO_DIR=...`.

```bash
# inside WSL; clone onto the Linux filesystem (faster than /mnt/c, and no CRLF issues)
git clone -b vivek/wsl-pipeline https://github.com/shilpitha-03/demo3-adaptive-sampling.git /root/demo3-adaptive-sampling
cd /root/demo3-adaptive-sampling/wsl-pipeline
bash setup_wsl.sh            # builds the envs and applies the patches below to ../demo3 (idempotent)
bash scripts/train.sh mw-assembly demo3 1
```

`setup_wsl.sh` edits tracked files under `demo3/`, so `git status` there shows them as modified.
One extra patch is needed on top of this repo's code: its `WorldModel.to()` sets the Ensemble
template's meta params to `None`. With tensordict 0.14 that breaks every forward pass (`KeyError: 'weight'`).
The `Ensemble._apply` patch already handles the meta template, so `patch_repo.py` turns that loop off.
Verified 2026-12-01 on the repo code with these patches: expert checkpoint loads and evaluates the
same as on upstream, and short DEMO3 (Meta-World) and TD-MPC2 (Robosuite) runs complete, with
tensordict 0.14.3 (this pipeline's envs). Not verified with the tensordict 0.6.2 / torch 2.14 env from `SETUP.md`.
That env doesn't run these patches unless `setup_wsl.sh` is run against it.
The humanoid tasks (`ms-humanoid-*`) were removed from this repo's `maniskill_stages.py`, so they are unavailable here.

## Status on this machine (verified 2026-11-30)

| Domain | Status |
|---|---|
| Robosuite (4 tasks) | ✅ trains end to end (EGL rendering on the GPU) |
| Meta-World (5 tasks) | ✅ trains end to end, full DEMO3 path checked (demos → BC pretrain → discriminators → online). Renders on the CPU via OSMesa |
| ManiSkill3 manipulation + humanoids (7 tasks) | ❌ SAPIEN needs a GPU Vulkan driver, and WSL only offers llvmpipe. It segfaults even with `obs=state`. Needs native Linux (dual-boot) or a remote Linux GPU, where `setup_wsl.sh` and `scripts/` work unchanged |

## Artifacts so far

| Task | Expert | Demos |
|---|---|---|
| mw-assembly | `experts/logs/mw-assembly-dense/1/expert/models/agent_250000.pt`: 100 % eval success at 249k steps | `demos/mw-assembly-semi_trajectories_5.pkl`: 5/5 successful, 101 steps each, RGB 224² + proprio, stages 0→1→2 |

Paths are relative to `/root/demo3-runs/` in WSL.

## Layout

| Where | What |
|---|---|
| `../demo3` (this repo) or WSL `/root/demo3` | DEMO3 source + local patches (see "Repo patches" below) |
| WSL `/root/envs/demo3` | ManiSkill3 (`3.0.0b18`, SAPIEN `3.0.0b1`) + Meta-World, MuJoCo 2.3.7 |
| WSL `/root/envs/demo3-robosuite` | Robosuite 1.4.1, MuJoCo 3.1.5 (incompatible with Meta-World, as upstream) |
| WSL `/root/demo3-runs/` | All outputs: `experts/`, `demos/`, `logs/<task>-semi/<seed>/<method>/`, `*.log` |
| `setup_wsl.sh` | Idempotent environment build (torch 2.11 + cu128 for the RTX 50-series) |
| `scripts/` | Pipeline scripts below. `common.sh` holds the paper's task list, demo counts and step budgets |

Everything runs inside WSL. Windows Smart App Control blocks unsigned Python on the host, and ManiSkill doesn't support Windows anyway.
From PowerShell, open a shell with `wsl -d Ubuntu-22.04 -u root`, then `cd` into this `wsl-pipeline/` folder. All commands below run from there.

## Pipeline (same as the paper)

The authors do **not** release the demonstration datasets. The paper generates them in two steps:

```bash
# 1. State-based TD-MPC2 expert on the dense-reward version of the task
bash scripts/train_expert.sh mw-assembly 1000000         # checkpoint every 50k: save_freq=50000
bash scripts/resume_expert.sh mw-assembly                 # warm-start from the latest checkpoint after a crash/sleep
#    You don't need the full run: stop once evals are near 100 % success (mw-assembly: ~250k steps).
#    ManiSkill: you can skip this and use the authors' TD-MPC2 checkpoints:
#    https://drive.google.com/drive/folders/1SQukMBzW2D-aeS_7X_7GbGGaEoqEGKeu

# 2. Roll it out in the multi-stage task and record RGB + proprio + stage rewards (successes only)
bash scripts/collect_demos.sh mw-assembly                 # uses step-1 checkpoint, Table 4 demo count
bash scripts/collect_demos.sh ms-stack-cube /path/to/ckpt.pt

# 3. Train DEMO3 (or a baseline) from pixels with sparse stage rewards
bash scripts/train.sh mw-assembly demo3 1                 # task, method, seed
bash scripts/train.sh mw-assembly modem 1
bash scripts/train.sh mw-assembly tdmpc2 1                # needs no demos

# Long runs: use the watchdog. It restarts after GPU faults (crash, or a log that stops growing)
# and warm-starts from the newest agent_N.pt + disc_N.pt (checkpoint every 50k steps).
.\run_awake.ps1 "bash scripts/watchdog.sh mw-assembly demo3 1"    # from PowerShell; keeps Windows awake
#   events: /root/demo3-runs/watchdog-mw-assembly-demo3-s1.log   training log: /root/demo3-runs/mw-assembly-demo3-s1.log

# Full sweep (resumable; skips finished runs): domain ∈ ms | mw | humanoid | robosuite | all
bash scripts/run_paper.sh mw "demo3 modem tdmpc2" "1 2 3 4 5"
```

Any extra `key=value` arguments go straight to Hydra, e.g. `steps=50000 disable_wandb=false wandb_entity=<you>`.
Eval results are written as CSV (`save_csv=true`) in each run's log directory.

## Tasks (Table 1 / Table 4)

| Domain | Tasks (`scripts/` key) | Demos | Steps |
|---|---|---|---|
| ManiSkill3 | ms-peg-insertion, ms-pick-place / ms-stack-cube / ms-poke-cube, ms-lift-peg-upright | 100, 100 / 25 / 5, 5 | 500k |
| Meta-World | mw-assembly, mw-peg-insert-side, mw-stick-push, mw-stick-pull, mw-pick-place | 5 each | 500k |
| ManiSkill3 humanoid | ms-humanoid-place-apple, ms-humanoid-transport-box | 5 each | 100k |
| Robosuite | robosuite-lift, robosuite-door, robosuite-pick-place-can, robosuite-stack | 5, 10, 10, 20 | 100k |

Methods:
- `demo3`: the paper's method. Dense reward = stage + β·tanh(stage discriminator) (Eq. 4), plus BC pretraining and 50 % demo oversampling.
- `demo3-upstream`: the released code as-is. **Its discriminators are trained but never used in the reward**: `Discriminator.set_trained()` is never called, so the dense reward is just `stage/n_stages + 1`. `demo3` turns the discriminator term on with our opt-in patch (`++discriminator.use_reward=true`).
- `modem`: no reward learning.
- `tdmpc2`: no demos.
LaNE, the paper's third baseline, lives in a separate repo (github.com/PhilipZRH/LaNE) and isn't set up here.

## Differences from the paper's setup (this machine: RTX 5060 Laptop 8 GB, 31 GB RAM)

- **Replay buffer 150k instead of 300k.** At 128×128×2 cameras, 300k steps is about 29 GB. Override with `BUFFER_SIZE=300000` on a bigger machine. This only matters for the 500k-step tasks.
- **Meta-World renders on the CPU (OSMesa).** WSL has no NVIDIA EGL device. This only affects speed.
- **Repo patches**, applied by `setup_wsl.sh`:
  - `Ensemble._apply` skips the meta-device template (torch ≥ 2.5).
  - `MUJOCO_GL` uses `setdefault` so it can be overridden.
  - `scripts/patch_repo.py` adds two fixes:
    - **Demo saving:** `evaluate.py` splits the env `info` per environment only where it has a per-env dimension. With tensordict 0.14, saving demos otherwise crashes.
    - **Warm start:** `+resume_from=<agent ckpt> [+resume_disc=<disc ckpt>] +resume_step=<n>` loads the checkpoints, skips BC pretraining and continues the step count. Checkpoints now also save the policy-loss scale and the discriminator flags. The replay buffer and Adam state still restart fresh, so expect a short dip in eval performance after a warm start.
    - **Discriminator reward opt-in:** `++discriminator.use_reward=true`; see Methods.
- **GPU faults.** Even with driver 621.40, this laptop GPU logs NVIDIA event 153 roughly every 1–2 h of sustained load. The training process then crashes or hangs. `scripts/watchdog.sh` handles both automatically.
- **Meta-World replay memory.** One 224×224 frame is about 150 KB per step, so 150k steps take about 23 GB, more than WSL's default ~15 GB. `train.sh` therefore defaults to 60k for Meta-World and 150k elsewhere. Override with `BUFFER_SIZE=...`, after raising WSL's memory (next item).
- **Model size.** The repo's config gives about 11.5M parameters (5 Q-functions, plus a separate encoder per camera), not the paper's quoted 5.4M. Upstream defaults are left as they are.
- **WSL memory.** WSL defaults to half the host RAM (about 15 GB). To give it more, create `%USERPROFILE%\.wslconfig` containing `[wsl2]`, `memory=26GB`, `swap=16GB`, then run `wsl --shutdown`.
- **Compute.** The paper reports about 5 h per 100k steps on an RTX 3090. The full grid (16 tasks × 3 methods × 5 seeds) is not realistic on one laptop GPU. Start with one task and seed per domain.
