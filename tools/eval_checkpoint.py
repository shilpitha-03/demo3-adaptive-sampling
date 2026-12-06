"""
Pre-registered 200-episode test of one run's checkpoint on a FIXED set of 200 layouts.

Every run (every arm, every seed) is tested on exactly the same 200 initial layouts:
10 seeded resets x 20 parallel envs. In ManiSkill 3.0.1 a seeded reset places the cubes inside
torch.random.fork_rng() + torch.manual_seed(seed), with one torch.rand(num_envs, 2) call for the
whole batch. So the layouts depend only on (seed, num_envs), and both are hardcoded below. Nothing
that ran before the reset matters. The initial cube positions of every episode are written out as a
fingerprint, so two runs' outputs can be checked for identical layouts (layout_sha256).

The agent and env are rebuilt from the run's own composed config (<run>/config.yaml), so obs mode,
model size, IK solver etc. match training. Only num_envs is changed (to 20). Success = success flag
at the last step of the episode (same as eval.csv's episode_success). The MPPI planner is seeded
with POLICY_SEED, the same for every run.

Usage (repo root, after `source env.sh`, one GPU job at a time):
    python tools/eval_checkpoint.py <run_dir> [--ckpt agent_300000.pt] [--out <dir>]
Writes <out>/test200_<ckpt stem>.json (summary) and .csv (one row per episode).
Default <out> = <run_dir>/test200.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["LAZY_LEGACY_OP"] = "0"
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "demo3"))

import warnings  # noqa: E402

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

# ---- the fixed test protocol (never change once results exist) -----------------------------------
TEST_SEEDS = list(range(900_000, 900_010))  # 10 seeded resets
NUM_ENVS = 20                               # x 20 parallel envs = 200 layouts
POLICY_SEED = 0                             # planner RNG, same for every run
PROTOCOL = dict(test_seeds=TEST_SEEDS, num_envs=NUM_ENVS, policy_seed=POLICY_SEED, n_episodes=200)

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("--ckpt", default="agent_300000.pt", help="file in <run_dir>/models/")
ap.add_argument("--out", default=None)
ap.add_argument("--layouts-only", action="store_true",
                help="only reset the 10 seeds and print the layout hash (no rollouts, no checkpoint needed)")
a = ap.parse_args()
run = Path(a.run_dir).resolve()
ckpt = run / "models" / a.ckpt
out = Path(a.out) if a.out else run / "test200"
assert a.layouts_only or ckpt.exists(), f"missing checkpoint {ckpt}"
assert torch.cuda.is_available(), "needs the GPU (run alone: one GPU job at a time)"
out.mkdir(parents=True, exist_ok=True)
stem = f"test200_{ckpt.stem}"

# ---- config: the run's composed Hydra config, num_envs overridden -----------------------------------
import hydra.utils  # noqa: E402

hydra.utils.get_original_cwd = os.getcwd  # parse_cfg asks Hydra for the cwd; there is no Hydra app here
from common.parser import parse_cfg  # noqa: E402
from common.seed import set_seed  # noqa: E402
from envs import make_env  # noqa: E402
from tdmpc2 import TDMPC2  # noqa: E402

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")

raw = OmegaConf.load(run / "config.yaml")
raw.num_envs = NUM_ENVS
raw.log_in_run_dir = False  # work_dir is unused here; avoids needing a Hydra runtime
raw.save_video = False
raw.save_trajectory = False
raw.checkpoint = str(ckpt)
cfg = parse_cfg(raw)
set_seed(POLICY_SEED)

t_start = time.time()
env = make_env(cfg)
agent = TDMPC2(cfg)
if not a.layouts_only:
    agent.load(str(ckpt))
t_built = time.time()


def layout(env):
    """Initial xy of both cubes and yaw quaternion z,w for every env (the layout fingerprint)."""
    u = env.unwrapped
    pa, pb = u.cubeA.pose.p[:, :2], u.cubeB.pose.p[:, :2]
    qa, qb = u.cubeA.pose.q[:, [0, 3]], u.cubeB.pose.q[:, [0, 3]]
    return torch.cat([pa, pb, qa, qb], 1).cpu().numpy().astype(np.float64)


if a.layouts_only:
    lay = []
    for seed in TEST_SEEDS:
        env.reset(seed=seed)
        lay.append(layout(env))
    print("layout_sha256", hashlib.sha256(np.round(np.concatenate(lay), 6).tobytes()).hexdigest())
    sys.exit(0)

rows, layouts = [], []
for bi, seed in enumerate(TEST_SEEDS):
    obs, t = env.reset(seed=seed), 0
    L = layout(env)
    layouts.append(L)
    done = torch.tensor(False)
    max_stage = None
    while not done.any():
        torch.compiler.cudagraph_mark_step_begin()
        action = agent.act(obs, t0=t == 0, eval_mode=True)
        obs, reward, done, info = env.step(action)
        max_stage = reward if max_stage is None else torch.maximum(max_stage, reward)
        t += 1
    assert done.all()
    succ = info["success"].reshape(-1).cpu().numpy().astype(bool)
    ms = max_stage.reshape(-1).cpu().numpy()
    for i in range(NUM_ENVS):
        rows.append(dict(episode=bi * NUM_ENVS + i, reset_seed=seed, env=i, success=int(succ[i]),
                         max_stage=int(ms[i]), steps=t, cubeA_x=L[i, 0], cubeA_y=L[i, 1],
                         cubeB_x=L[i, 2], cubeB_y=L[i, 3]))
    print(f"reset {bi + 1}/{len(TEST_SEEDS)} (seed {seed}): {succ.sum()}/{NUM_ENVS} success "
          f"[{time.time() - t_built:.0f}s]", flush=True)
t_eval = time.time()

# Determinism check: re-reset every seed after all that rollout history; layouts must be identical.
relayout = []
for seed in TEST_SEEDS:
    env.reset(seed=seed)
    relayout.append(layout(env))
same = all(np.array_equal(x, y) for x, y in zip(layouts, relayout))
lay = np.round(np.concatenate(layouts), 6)  # rounded so the hash is stable to float noise
sha = hashlib.sha256(lay.tobytes()).hexdigest()

import pandas as pd  # noqa: E402

df = pd.DataFrame(rows)
df.to_csv(out / f"{stem}.csv", index=False, float_format="%.6f")
n = len(df); k = int(df.success.sum()); p = k / n
summary = dict(
    run_dir=str(run), checkpoint=str(ckpt), n_episodes=n, n_success=k, success=p,
    success_wilson95=[float(x) for x in
                      ((p + 1.92 / n - 1.96 * np.sqrt(p * (1 - p) / n + 0.96 / n ** 2)) / (1 + 3.84 / n),
                       (p + 1.92 / n + 1.96 * np.sqrt(p * (1 - p) / n + 0.96 / n ** 2)) / (1 + 3.84 / n))],
    reached_stage_ge={s: float((df.max_stage >= s).mean()) for s in (1, 2, 3)},
    layout_sha256=sha, layouts_identical_on_re_reset=bool(same), protocol=PROTOCOL,
    seconds=dict(build=round(t_built - t_start, 1), episodes=round(t_eval - t_built, 1),
                 total=round(time.time() - t_start, 1)),
    code_commit=os.popen(f"git -C {REPO} rev-parse HEAD").read().strip(),
)
(out / f"{stem}.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
if not same:
    sys.exit("ERROR: layouts changed on re-reset; the fixed-layout protocol does not hold")
