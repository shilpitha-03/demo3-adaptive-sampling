"""
Value-anchor check (CPU only, no rollouts): the agent's predicted value on the 25 demo episodes,
per demo stage label, at each saved checkpoint.

Training logs hold no Q/value outputs (only losses and the reward model's dense reward on eval
episodes), so the value is recomputed from checkpoints:
    V(s) = mean over the 5 Q heads of Q(z, mu(z)),  z = encoder(obs), mu = policy-prior mean
for every demo row (the observation after each demo action; the reset row is skipped), grouped by
that row's stage label 0..3 (3 = success). Same 25 demos (stack-cube-rgb-25.pkl) for every run.

Usage (repo root):
    CUDA_VISIBLE_DEVICES="" python analysis/presentation/value_anchor.py OUT.csv RUN_DIR[=arm:seed] ...
Each RUN_DIR needs config.yaml and models/agent_<step>.pt.
"""
import os
import sys
from pathlib import Path

os.environ["LAZY_LEGACY_OP"] = "0"
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "demo3"))
import warnings  # noqa: E402

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import hydra.utils  # noqa: E402

hydra.utils.get_original_cwd = os.getcwd
from common import math  # noqa: E402
from common.parser import parse_cfg  # noqa: E402
from common.world_model import WorldModel  # noqa: E402
from storage.data_utils import load_dataset_as_td  # noqa: E402

torch.set_num_threads(int(os.environ.get("THREADS", 4)))
STEPS = [50_000, 100_000, 150_000, 200_000, 250_000, 300_000]
DEMOS = os.path.expanduser("~/Documents/demo3/demos/authors-teacher/stack-cube-rgb-25.pkl")

out_csv = Path(sys.argv[1])
specs = sys.argv[2:]
tds = load_dataset_as_td(DEMOS)
tds = sorted(tds, key=lambda t: float(t["action"][1:].sum()))  # undo the loader's shuffle (deterministic order)
obs_all = torch.cat([t["obs"][1:] for t in tds])           # skip the reset row
lab_all = torch.cat([t["reward"][1:] for t in tds]).long().numpy()
print(f"{len(tds)} demos, {len(lab_all)} rows, labels", np.bincount(lab_all, minlength=4))

rows = []
for spec in specs:
    run, tag = (spec.split("=", 1) + [None])[:2]
    run = Path(run)
    arm, seed = tag.split(":") if tag else (run.name, "?")
    raw = OmegaConf.load(run / "config.yaml")
    raw.log_in_run_dir = False
    cfg = parse_cfg(raw)
    cfg.obs_shape = {k: tuple(v.shape[1:]) for k, v in obs_all.items()}
    cfg.action_dim = tds[0]["action"].shape[-1]
    model = WorldModel(cfg).eval()
    for step in STEPS:
        ck = run / "models" / f"agent_{step}.pt"
        if not ck.exists():
            continue
        sd = torch.load(ck, map_location="cpu", weights_only=False)["model"]
        model.load_state_dict(sd)
        vals = []
        with torch.no_grad():
            for i in range(0, len(lab_all), 256):
                o = obs_all[i:i + 256]
                z = model.encode(o, None)
                mu = model.pi(z, None)[0]
                q = model.Q(z, mu, None, return_type="all")          # (num_q, B, bins)
                v = torch.stack([math.two_hot_inv(q[j], cfg) for j in range(cfg.num_q)]).mean(0)
                vals.append(v.view(-1))
        v = torch.cat(vals).numpy()
        r = dict(arm=arm, seed=int(seed) if seed != "?" else -1, run=run.name, step=step)
        for s in range(4):
            r[f"v_stage{s}"] = float(v[lab_all == s].mean())
        r["v_all"] = float(v.mean())
        rows.append(r)
        print(arm, seed, step, " ".join(f"{r[f'v_stage{s}']:.1f}" for s in range(4)), flush=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False, float_format="%.4f")
print("wrote", out_csv)
