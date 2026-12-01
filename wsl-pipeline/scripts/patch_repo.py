"""Local patches to the DEMO3 repo (idempotent). Applied by setup_wsl.sh.

1) evaluate.py: with tensordict>=0.14, the env's `info` TensorDict has batch_size=() and
   non-numeric entries become unbatched NonTensorData, so splitting `info` per env for the
   trajectory saver crashed ("indexing a tensordict with td.batch_dims==0"). Split only
   entries that actually have a per-env dimension.

2) Warm start for TD-MPC2 / DEMO3 training. New Hydra options (pass with a leading '+'):
     +resume_from=/path/agent_150000.pt   load agent weights (and policy-loss scale, if saved)
     +resume_disc=/path/disc_150000.pt    DEMO3 only: load stage discriminators
     +resume_step=150000                  continue the env-step counter from here
   The replay buffer and Adam state restart fresh: the agent acts with its loaded policy right
   away, BC pretraining is skipped, and gradient updates resume once 2 episodes are buffered.
   Checkpoints now also store the RunningScale (policy-loss scale) and discriminator `trained`
   flags, so warm starts from new checkpoints don't suffer the post-resume eval dip.

3) Opt-in discriminator reward: +discriminator.use_reward=true
   Upstream never calls Discriminator.set_trained(), so get_reward() always uses 0 for the
   discriminator term and the dense reward reduces to stage/n_stages + 1 (paper Eq. 4 without
   the beta*tanh(delta) shaping). With use_reward=true a stage's discriminator output is used
   once it has received its first update. Default (false) keeps upstream behaviour.

4) world_model.py (shared demo3-adaptive-sampling repo only): WorldModel.to() there sets the
   Ensemble template's meta parameters to None before moving to the GPU. With tensordict 0.14
   that breaks every forward pass (KeyError: 'weight' in to_module). The Ensemble._apply patch
   in setup_wsl.sh already keeps the meta template off .to(), so that loop is switched off when
   the _apply patch is present. No-op on upstream DEMO3, which has no such loop.

Usage: python scripts/patch_repo.py /root/demo3
"""
import sys
from pathlib import Path

repo = Path(sys.argv[1]) / "demo3"
MARK = "# [warm-start patch]"


def apply(path, edits):
    """edits: list of (old, new). Skipped when `new` is already present."""
    p = repo / path
    with open(p, newline="") as f:
        raw = f.read()
    crlf = "\r\n" in raw  # a Windows checkout has CRLF endings; anchors below use \n
    s = raw.replace("\r\n", "\n")
    changed = False
    for old, new in edits:
        if new in s:
            continue
        assert s.count(old) == 1, f"{path}: anchor not found (upstream changed?): {old[:60]!r}"
        s = s.replace(old, new)
        changed = True
        print(f"patched {path}: {old.strip().splitlines()[0][:60]}")
    if changed:
        with open(p, "w", newline="") as f:
            f.write(s.replace("\n", "\r\n") if crlf else s)


# ---- 1) evaluate.py per-env info split -------------------------------------------------------
apply("evaluate.py", [(
    "                            [dict(zip(info, t)) for t in zip(*info.values())],\n",
    "                            [  # [per-env info patch]\n"
    "                                {k: (v[i] if torch.is_tensor(v) and v.ndim > 0 else v) for k, v in info.items()}\n"
    "                                for i in range(cfg.num_envs)\n"
    "                            ],\n",
)])

# ---- 2) warm start ---------------------------------------------------------------------------
TRAIN_BLOCK = f'''    if cfg.get("resume_from", None):  {MARK} v2
        trainer.agent.load(cfg.resume_from)
        if cfg.get("resume_disc", None) and hasattr(trainer, "disc"):
            trainer.disc.load(cfg.resume_disc)
        trainer._step = int(cfg.get("resume_step", 0))
        trainer._update_start = trainer._step + 2 * cfg.episode_length * cfg.num_envs
        trainer._resumed = True
        print(f"Warm start from {{cfg.resume_from}} at step {{trainer._step:,}}; "
              f"updates resume at step {{trainer._update_start:,}}")
    trainer.train()
'''
TRAIN_BLOCK_V1 = f'''    if cfg.get("resume_from", None):  {MARK}
        trainer.agent.load(cfg.resume_from)
        trainer._step = int(cfg.get("resume_step", 0))
        trainer._update_start = trainer._step + 2 * cfg.episode_length * cfg.num_envs
        print(f"Warm start from {{cfg.resume_from}} at step {{trainer._step:,}}; "
              f"updates resume at step {{trainer._update_start:,}}")
    trainer.train()
'''
s = (repo / "train.py").read_text()
apply("train.py", [(TRAIN_BLOCK_V1 if TRAIN_BLOCK_V1 in s else "    trainer.train()\n", TRAIN_BLOCK)])

GUARDS = [
    # don't update until the (empty) buffer has a couple of episodes
    ("            if self._step >= self.cfg.seed_steps:\n                if self._step == self.cfg.seed_steps:",
     f"            if self._step >= self.cfg.seed_steps and self._step >= getattr(self, \"_update_start\", 0):  {MARK}\n"
     "                if self._step == self.cfg.seed_steps:"),
    # first reset after a warm start has no previous episode to store
    ("                if self._step > 0:\n                    tds = torch.cat(self._tds)",
     f"                if self._step > 0 and hasattr(self, \"_tds\"):  {MARK}\n                    tds = torch.cat(self._tds)"),
]
apply("trainer/online_trainer.py", GUARDS)
apply("trainer/demo3_trainer.py", GUARDS + [(
    "        if self.cfg.get(\"policy_pretraining\", False):\n            self.pretrain()",
    f"        if self.cfg.get(\"policy_pretraining\", False) and not getattr(self, \"_resumed\", False):  {MARK}\n"
    "            self.pretrain()",
)])

# agent checkpoints also carry the RunningScale used to normalise the policy loss
apply("tdmpc2.py", [
    ('        torch.save({"model": self.model.state_dict()}, fp)',
     f'        torch.save({{"model": self.model.state_dict(), "scale": self.scale.state_dict()}}, fp)  {MARK}'),
    ('        self.model.load_state_dict(state_dict["model"])\n',
     '        self.model.load_state_dict(state_dict["model"])\n'
     f'        if "scale" in state_dict:  {MARK}\n'
     '            self.scale.load_state_dict(state_dict["scale"])\n'),
])

# discriminator checkpoints carry `trained` flags and can be loaded
apply("common/discriminator.py", [
    ('        torch.save({"discriminator": self.state_dict()}, fp)\n',
     f'        torch.save({{"discriminator": self.state_dict(), "trained": list(self.trained)}}, fp)  {MARK}\n'
     '\n'
     f'    def load(self, fp):  {MARK}\n'
     '        sd = torch.load(fp)\n'
     '        self.load_state_dict(sd["discriminator"])\n'
     '        self.trained = list(sd.get("trained", self.trained))\n'),
    # ---- 3) opt-in: actually use a stage's discriminator in the reward once it has been updated
    ('            disc_losses += [float(disc_loss.mean().item())]\n',
     '            disc_losses += [float(disc_loss.mean().item())]\n'
     '            if self._cfg.get("use_reward", False):  # [disc-reward opt-in patch]\n'
     '                self.trained[stage_idx] = True\n'),
])

# ---- 4) shared repo: meta-param nulling in WorldModel.to() conflicts with tensordict 0.14 -------
NULL_LOOP = (
    "        for module in self.modules():\n"
    "            for name, param in list(module._parameters.items()):\n"
    "                if param is not None and param.is_meta:\n"
    "                    module._parameters[name] = None\n"
)
wm = (repo / "common/world_model.py").read_text().replace("\r\n", "\n")
layers = (repo / "common/layers.py").read_text().replace("\r\n", "\n")
if NULL_LOOP in wm and "def _apply(self, fn" in layers:
    apply("common/world_model.py", [(
        NULL_LOOP,
        "        # [meta-null patch] Ensemble._apply (layers.py) already keeps the meta template off .to();\n"
        "        # nulling its params here breaks tensordict>=0.14 to_module (KeyError: 'weight').\n",
    )])
