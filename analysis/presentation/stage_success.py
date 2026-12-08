"""
Stage-wise (subtask) success per arm: did any arm reach the intermediate stages more often, even
where final success did not differ? Analysis only (reads results/; no rollouts).

Stages of ms-stack-cube-semi: 1 = cube A grasped, 2 = cube A on cube B, 3 = success (A on B,
released, static). "Reach stage k" = the episode's label was >= k at some step.

Three sources, every one with 5 seeds per arm:
  test200   300k checkpoints on the same 200 layouts (results/<arm>/seed*/test200/*.csv, max_stage)
  eval      32-episode evals every 5k steps (eval.csv stage_k_success): mean over 0-300k (AUC) and
            over the last 5 evals (280-300k)
  train     last-64 training episodes, logged every 1,600 steps (train.csv train_reach_stage{k}):
            mean over 0-300k
Conditional pass rates: P(reach k+1 | reach k); "kept" = P(final success | reached stage 3).
CIs: 95% percentile bootstrap over seeds, 10,000 resamples; differences resample arms independently.

Usage (repo root): python analysis/presentation/stage_success.py
Writes analysis/presentation/stage_success.md, tables/stage_success_*.csv, figures/fig7_stage_success.{png,pdf}
"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "analysis" / "presentation"
ARMS = ["baseline", "fixed", "floor"]
COLOR = {"baseline": "#257de0", "fixed": "#f47230", "floor": "#00b894"}
B, N_BOOT = 300_000, 10_000
GRID = np.arange(0, B + 1, 5000)
rng = np.random.default_rng(0)
plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e2e2e2",
                     "axes.edgecolor": "#e2e2e2", "legend.frameon": False, "savefig.dpi": 200, "pdf.fonttype": 42})

rows = []
for arm in ARMS:
    for sd in sorted((REPO / "results" / arm).glob("seed*_*")):
        m = re.fullmatch(r"seed(\d+)_(\w+)", sd.name)
        if not m:
            continue
        e = pd.read_csv(sd / "eval.csv"); e = e[e.step <= B + 100]
        t = pd.read_csv(sd / "train.csv"); t = t[t.step <= B + 100]
        ep = pd.read_csv(sd / "test200" / "test200_agent_300000.csv")
        r = dict(arm=arm, seed=int(m.group(1)), machine=m.group(2))
        # test200
        for k in (1, 2, 3):
            r[f"test_reach{k}"] = float((ep.max_stage >= k).mean())
        r["test_final"] = float(ep.success.mean())
        r["test_pass01"] = r["test_reach1"]
        r["test_pass12"] = float((ep.max_stage >= 2).sum() / max((ep.max_stage >= 1).sum(), 1))
        r["test_pass23"] = float((ep.max_stage >= 3).sum() / max((ep.max_stage >= 2).sum(), 1))
        r["test_kept"] = float(ep.success.sum() / max((ep.max_stage >= 3).sum(), 1))
        # eval over training
        for k in (1, 2, 3):
            v = e[f"stage_{k}_success"].values
            r[f"eval_auc{k}"] = np.trapezoid(np.interp(GRID, e.step.values, v), GRID) / B
            r[f"eval_late{k}"] = float(v[-5:].mean())
        r["eval_auc_final"] = np.trapezoid(np.interp(GRID, e.step.values, e.episode_success.values), GRID) / B
        r["eval_late_final"] = float(e.episode_success.values[-5:].mean())
        # training episodes
        for k in (1, 2, 3):
            r[f"train_auc{k}"] = float(np.trapezoid(np.interp(GRID, t.step.values, t[f"train_reach_stage{k}"].values), GRID) / B)
        r["_curves"] = {k: np.interp(GRID, e.step.values, e[f"stage_{k}_success"].values) for k in (1, 2, 3)}
        rows.append(r)
curves = {(r["arm"], r["seed"]): r.pop("_curves") for r in rows}
M = pd.DataFrame(rows)
assert (M.groupby("arm").size() == 5).all()
M.to_csv(OUT / "tables" / "stage_success_per_seed.csv", index=False, float_format="%.4f")


def bm(x):
    x = np.asarray(x, float)
    return x[rng.integers(0, len(x), size=(N_BOOT, len(x)))].mean(1)


METRICS = [
    ("test_reach1", "200-ep test: reached stage 1 (grasp)"),
    ("test_reach2", "200-ep test: reached stage 2 (A on B)"),
    ("test_reach3", "200-ep test: reached stage 3 (success) at some step"),
    ("test_final", "200-ep test: success at the last step"),
    ("test_pass12", "200-ep test: P(stage 2 | stage 1)"),
    ("test_pass23", "200-ep test: P(stage 3 | stage 2)"),
    ("test_kept", "200-ep test: P(success at end | reached stage 3)"),
    ("eval_auc1", "eval, mean over 0-300k: reached stage 1"),
    ("eval_auc2", "eval, mean over 0-300k: reached stage 2"),
    ("eval_auc3", "eval, mean over 0-300k: reached stage 3"),
    ("eval_late1", "eval, last 5 evals (280-300k): reached stage 1"),
    ("eval_late2", "eval, last 5 evals: reached stage 2"),
    ("eval_late3", "eval, last 5 evals: reached stage 3"),
    ("train_auc1", "training episodes, mean over 0-300k: reached stage 1"),
    ("train_auc2", "training episodes, mean over 0-300k: reached stage 2"),
    ("train_auc3", "training episodes, mean over 0-300k: reached stage 3"),
]
L = ["# Stage-wise (subtask) success per arm", "",
     "Generated by `stage_success.py`. 5 seeds per arm; mean [95% bootstrap CI over seeds]; percentages of episodes. No significance tests.", "",
     "| Metric | baseline | fixed | floor | fixed − baseline | floor − baseline | floor − fixed |", "|---|---|---|---|---|---|---|"]
out = []
for key, label in METRICS:
    cells, dists = [], {}
    for a in ARMS:
        v = M[M.arm == a][key].values
        dists[a] = bm(v); lo, hi = np.percentile(dists[a], [2.5, 97.5])
        cells.append(f"{v.mean() * 100:.1f} [{lo * 100:.1f}, {hi * 100:.1f}]")
        out.append(dict(metric=key, comparison=a, mean=v.mean(), ci_lo=lo, ci_hi=hi))
    for a, b in [("fixed", "baseline"), ("floor", "baseline"), ("floor", "fixed")]:
        d = M[M.arm == a][key].mean() - M[M.arm == b][key].mean()
        lo, hi = np.percentile(dists[a] - dists[b], [2.5, 97.5])
        cells.append(f"{d * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]")
        out.append(dict(metric=key, comparison=f"{a}-{b}", mean=d, ci_lo=lo, ci_hi=hi))
    L.append(f"| {label} | " + " | ".join(cells) + " |")
pd.DataFrame(out).to_csv(OUT / "tables" / "stage_success_arms.csv", index=False, float_format="%.4f")
(OUT / "stage_success.md").write_text("\n".join(L) + "\n")
print("\n".join(L))

# figure: eval stage reach over training (top) + 200-ep test reach by stage (bottom right)
fig, axs = plt.subplots(1, 4, figsize=(21, 5.4), constrained_layout=True,
                        gridspec_kw=dict(width_ratios=[1, 1, 1, 1.15]))
names = ["reached stage 1: grasp A", "reached stage 2: A on B", "reached stage 3: success"]
for k, ax in zip((1, 2, 3), axs[:3]):
    for a in ARMS:
        C = np.array([curves[(a, s)][k] for s in sorted(M[M.arm == a].seed)]) * 100
        C = pd.DataFrame(C.T).rolling(3, min_periods=1).mean().values.T
        lo, hi = np.percentile(C[rng.integers(0, 5, size=(N_BOOT, 5))].mean(1), [2.5, 97.5], axis=0)
        ax.fill_between(GRID / 1e3, lo, hi, color=COLOR[a], alpha=0.16, lw=0)
        ax.plot(GRID / 1e3, C.mean(0), color=COLOR[a], lw=2.6, label=a)
    ax.set_title(names[k - 1]); ax.set_xlabel("environment steps (thousands)"); ax.set_ylim(-2, 102)
    ax.set_xticks(range(0, 301, 100))
axs[0].set_ylabel("% of 32 eval episodes\n(3-eval moving average)"); axs[0].legend(loc="upper left")
ax = axs[3]
labels = ["stage 1", "stage 2", "stage 3", "final"]
keys = ["test_reach1", "test_reach2", "test_reach3", "test_final"]
for i, a in enumerate(ARMS):
    x = np.arange(4) + (i - 1) * 0.26
    mu = [M[M.arm == a][k].mean() * 100 for k in keys]
    ci = np.array([np.percentile(bm(M[M.arm == a][k].values), [2.5, 97.5]) * 100 for k in keys]).T
    ax.bar(x, mu, width=0.24, color=COLOR[a], label=a)
    ax.errorbar(x, mu, yerr=[np.array(mu) - ci[0], ci[1] - np.array(mu)], fmt="none", ecolor="#333333", capsize=3, lw=1.2)
ax.set_xticks(range(4)); ax.set_xticklabels(labels); ax.set_ylim(50, 102)
ax.set_title("300k checkpoints, 200-ep test"); ax.set_ylabel("% of 200 episodes reaching it")
fig.savefig(OUT / "figures" / "fig7_stage_success.png", facecolor="white")
fig.savefig(OUT / "figures" / "fig7_stage_success.pdf", facecolor="white")
print("wrote fig7_stage_success")
