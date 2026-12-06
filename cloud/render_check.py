"""Render check for a fresh pod: a StackCube RGB env must reset and step with non-zero camera images.
Exit code 0 = OK, anything else = FAIL (bootstrap.sh stops)."""
import sys

import gymnasium as gym
import numpy as np
import torch

import mani_skill.envs  # noqa: F401  (registers StackCube-v1)

assert torch.cuda.is_available(), "torch sees no CUDA GPU"
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))
env = gym.make("StackCube-v1", obs_mode="rgb", num_envs=2, sim_backend="gpu")
obs, _ = env.reset(seed=0)
for _ in range(3):
    obs, *_ = env.step(env.action_space.sample())
imgs = {k: v["rgb"] for k, v in obs["sensor_data"].items() if "rgb" in v}
if not imgs:
    sys.exit("FAIL: no rgb camera in obs['sensor_data']")
ok = True
for cam, im in imgs.items():
    a = im.float().cpu().numpy()
    print(f"camera {cam}: shape {tuple(a.shape)}, mean {a.mean():.1f}, std {a.std():.1f}, max {a.max():.0f}")
    ok &= bool(a.max() > 0 and a.std() > 1)
env.close()
if not ok:
    sys.exit("FAIL: camera images are blank (all zero or constant): Vulkan rendering is not working")
print("RENDER CHECK OK")
