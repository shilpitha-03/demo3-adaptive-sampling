"""
Presentation figures and tables for the three sampler arms (baseline = uniform, fixed = 25% per
stage, floor = success floor), 5 seeds each, ms-stack-cube-semi RGB, everything up to 300k steps.
Analysis only: reads results/<arm>/seed*_*/{eval,train}.csv, results/test200.csv (200-episode
checkpoint tests) and analysis/presentation/value_anchor.csv (value_anchor.py). No training.

Usage (repo root):  python analysis/presentation/make_presentation.py
Writes into analysis/presentation/: figures/*.png + *.pdf, tables/*.csv, tables.md.

Metric definitions are the pre-registered ones (experiments/arms/README.md, tools/compare_arms.py):
  auc            mean eval success over 0..300k (trapezoid, 5k grid)
  steps_to_50    first eval step where the trailing 3-eval MA of success >= 50%
  first_above_5  first eval step with success > 5%
  success_300k   last eval at or before 300k (32 episodes)
  test200        200-episode test of the 300k checkpoint on fixed layouts (tools/eval_checkpoint.py)
CIs: 95% percentile bootstrap over seeds (10,000 resamples; differences resample arms independently).
No significance tests.
"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "analysis" / "presentation"
FIG, TAB = OUT / "figures", OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
ARMS = ["baseline", "fixed", "floor"]
LABEL = {"baseline": "baseline (uniform)", "fixed": "fixed (25% per stage)", "floor": "floor (success floor)"}
COLOR = {"baseline": "#257de0", "fixed": "#f47230", "floor": "#00b894"}
SEED_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#9b59b6"]
MACHINE = {"shilpitha": "RTX 5070 Laptop", "vivek": "RTX 5060 8 GB", "runpod": "RunPod RTX 4090"}
B, N_BOOT, MA, MIN_REACHED = 300_000, 10_000, 3, 5
EVAL_GRID = np.arange(0, B + 1, 5000)
TRAIN_GRID = np.arange(1600, B + 1, 1600)
rng = np.random.default_rng(0)
TEXT, TEXT2, GRID = "#191919", "#555555", "#e2e2e2"
plt.rcParams.update({
    "font.size": 14, "axes.titlesize": 16, "axes.labelsize": 14, "xtick.labelsize": 12.5,
    "ytick.labelsize": 12.5, "legend.fontsize": 12.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 200, "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", facecolor="white")
    fig.savefig(FIG / f"{name}.pdf", facecolor="white")
    plt.close(fig)


def boot_mean(x, n=N_BOOT):
    x = np.asarray(x, float)
    return x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)


def ci(d):
    return np.nanpercentile(d, [2.5, 97.5])


# ------------------------------------------------------------------ load
runs = []
for arm in ARMS:
    for sd in sorted((REPO / "results" / arm).glob("seed*_*")):
        m = re.fullmatch(r"seed(\d+)_(\w+)", sd.name)
        if not m:
            continue
        e = pd.read_csv(sd / "eval.csv"); t = pd.read_csv(sd / "train.csv")
        runs.append(dict(arm=arm, seed=int(m.group(1)), machine=m.group(2),
                         e=e[e.step <= B + 100].reset_index(drop=True),
                         t=t[t.step <= B + 100].reset_index(drop=True)))
assert all(sum(r["arm"] == a for r in runs) == 5 for a in ARMS), "expected 5 seeds per arm"
test = pd.read_csv(REPO / "results" / "test200.csv") if (REPO / "results" / "test200.csv").exists() else None

# ------------------------------------------------------------------ per-run metrics
rows = []
for r in runs:
    e = r["e"]; s = e.episode_success.values; st = e.step.values
    ma = pd.Series(s).rolling(MA, min_periods=MA).mean().values
    h50, h5 = np.nonzero(ma >= 0.5)[0], np.nonzero(s > 0.05)[0]
    r["curve"] = np.interp(EVAL_GRID, st, pd.Series(s).rolling(MA, min_periods=1).mean().values)
    row = dict(arm=r["arm"], seed=r["seed"], machine=r["machine"],
               auc=np.trapezoid(np.interp(EVAL_GRID, st, s), EVAL_GRID) / B,
               steps_to_50=float(st[h50[0]]) if len(h50) else np.nan,
               first_above_5=float(st[h5[0]]) if len(h5) else np.nan,
               success_300k=float(s[-1]))
    # stage transitions from eval reach rates: pass(s->s+1) = reach(s+1) / reach(s), reach(0) = 1
    reach = np.column_stack([np.ones(len(e))] + [e[f"stage_{k}_success"].values for k in (1, 2, 3)])
    for k in range(3):
        ok = reach[:, k] * 32 >= MIN_REACHED
        p = np.where(ok, reach[:, k + 1] / np.maximum(reach[:, k], 1e-9), np.nan)
        hit = np.nonzero(p > 0.5)[0]
        row[f"t_pass{k}"] = float(st[hit[0]]) if len(hit) else np.nan
    if test is not None:
        m = test[(test.arm == r["arm"]) & (test.seed == r["seed"])]
        row["test200"] = float(m.success.iloc[0]) if len(m) else np.nan
    rows.append(row)
M = pd.DataFrame(rows)
M.to_csv(TAB / "per_seed.csv", index=False, float_format="%.4f")

METRICS = [("auc", "AUC 0-300k", "pct"), ("steps_to_50", "Steps to 50% (3-eval MA)", "k"),
           ("first_above_5", "First eval > 5%", "k"), ("success_300k", "Success at 300k (32 ep)", "pct"),
           ("test200", "Success at 300k (200-ep test)", "pct")]
TRANS = [("t_pass0", "stage 0→1 (grasp)", "k"), ("t_pass1", "stage 1→2 (place on B)", "k"),
         ("t_pass2", "stage 2→3 (release, success)", "k")]


def fmt(v, kind, sign=False):
    if not np.isfinite(v):
        return "n/a"
    if kind == "k":
        return f"{v / 1e3:+.0f}k" if sign else f"{v / 1e3:.0f}k"
    return f"{v * 100:+.1f} pts" if sign else f"{v * 100:.1f}%"


def arm_table(metrics):
    out, md = [], []
    for key, label, kind in metrics:
        if key not in M:
            continue
        cells = []
        for a in ARMS:
            v = M[M.arm == a][key].dropna().values
            if len(v) == 0:
                cells.append("missing"); continue
            lo, hi = ci(boot_mean(v))
            out.append(dict(metric=key, arm=a, n=len(v), mean=v.mean(), ci_lo=lo, ci_hi=hi,
                            sd=v.std(ddof=1) if len(v) > 1 else np.nan, min=v.min(), max=v.max()))
            cells.append(f"{fmt(v.mean(), kind)} [{fmt(lo, kind)}, {fmt(hi, kind)}]" + ("" if len(v) == 5 else f" (n={len(v)})"))
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    return out, md


def pair_table(metrics):
    out, md = [], []
    pairs = [("fixed", "baseline"), ("floor", "baseline"), ("floor", "fixed")]
    for key, label, kind in metrics:
        if key not in M:
            continue
        cells = []
        for a, b in pairs:
            x = M[M.arm == b][key].dropna().values; y = M[M.arm == a][key].dropna().values
            if len(x) < 2 or len(y) < 2:
                cells.append("n/a"); continue
            lo, hi = ci(boot_mean(y) - boot_mean(x))
            out.append(dict(metric=key, pair=f"{a}-{b}", n_a=len(y), n_b=len(x), diff=y.mean() - x.mean(), ci_lo=lo, ci_hi=hi))
            cells.append(f"{fmt(y.mean() - x.mean(), kind, True)} [{fmt(lo, kind, True)}, {fmt(hi, kind, True)}]")
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    return out, md


L = ["# Tables (generated by make_presentation.py)", "",
     "95% percentile bootstrap CIs over seeds (10,000 resamples); n = 5 seeds per arm unless stated. No significance tests.", ""]
a_rows, a_md = arm_table(METRICS)
L += ["## 1. Per-arm metrics: mean [95% CI]", "", "| Metric | baseline | fixed | floor |", "|---|---|---|---|"] + a_md
p_rows, p_md = pair_table(METRICS)
L += ["", "## 2. Pairwise differences: mean difference [95% CI]", "",
      "| Metric | fixed − baseline | floor − baseline | floor − fixed |", "|---|---|---|---|"] + p_md
pd.DataFrame(a_rows).to_csv(TAB / "arm_metrics.csv", index=False, float_format="%.4f")
pd.DataFrame(p_rows).to_csv(TAB / "pairwise.csv", index=False, float_format="%.4f")

# minimum detectable AUC difference, two-sided alpha 0.05, power 0.80, n = 5 per arm (two-sample t)
n = 5; df = 2 * n - 2
tq = stats.t.ppf(0.975, df) + stats.t.ppf(0.80, df)
sd_pool = np.sqrt(np.mean([M[M.arm == a].auc.var(ddof=1) for a in ARMS]))
sd_base = M[M.arm == "baseline"].auc.std(ddof=1)
mde = dict(pooled=tq * sd_pool * np.sqrt(2 / n), baseline=tq * sd_base * np.sqrt(2 / n))
# exact check with the noncentral t: power at the pooled MDE
nc = mde["pooled"] / (sd_pool * np.sqrt(2 / n)); tc = stats.t.ppf(0.975, df)
power = 1 - stats.nct.cdf(tc, df, nc) + stats.nct.cdf(-tc, df, nc)
L += ["", "## 3. Minimum detectable AUC difference (80% power, two-sided α = 0.05, 5 vs 5 seeds)", "",
      f"- Within-arm SD of AUC, pooled over the 3 arms: {sd_pool * 100:.1f} pts → **MDE ≈ {mde['pooled'] * 100:.1f} AUC pts** "
      f"(two-sample t, df = {df}; noncentral-t power at that difference = {power:.2f}).",
      f"- Using the baseline arm's SD alone ({sd_base * 100:.1f} pts): MDE ≈ {mde['baseline'] * 100:.1f} AUC pts.",
      f"- Observed |floor − baseline| = {abs(M[M.arm == 'floor'].auc.mean() - M[M.arm == 'baseline'].auc.mean()) * 100:.1f} pts; "
      f"|fixed − baseline| = {abs(M[M.arm == 'fixed'].auc.mean() - M[M.arm == 'baseline'].auc.mean()) * 100:.1f} pts."]
pd.DataFrame([dict(sd_pooled=sd_pool, sd_baseline=sd_base, mde_pooled=mde["pooled"], mde_baseline=mde["baseline"],
                   n_per_arm=n, alpha=0.05, power=0.8)]).to_csv(TAB / "mde_auc.csv", index=False, float_format="%.4f")

# per-machine breakdown (baseline, fixed)
L += ["", "## 4. Per-machine breakdown (baseline and fixed; floor ran on RunPod RTX 4090 only)", "",
      "| Arm | Machine | Seeds | AUC | Steps to 50% | First > 5% | Success 300k (32) | Test200 |", "|---|---|---|---|---|---|---|---|"]
pm = []
for a in ("baseline", "fixed"):
    for mach, g in M[M.arm == a].groupby("machine"):
        pm.append(dict(arm=a, machine=mach, seeds=",".join(map(str, g.seed)), **{k: g[k].mean() for k, _, _ in METRICS if k in g}))
        L.append(f"| {a} | {mach} ({MACHINE[mach]}) | {','.join(map(str, g.seed))} | {fmt(g.auc.mean(), 'pct')} | "
                 f"{fmt(g.steps_to_50.mean(), 'k')} | {fmt(g.first_above_5.mean(), 'k')} | {fmt(g.success_300k.mean(), 'pct')} | "
                 + (("not tested (checkpoints not available)" if g.test200.notna().sum() == 0 else
                     fmt(g.test200.mean(), 'pct') + ("" if g.test200.notna().all() else f" (n={g.test200.notna().sum()})"))
                    if "test200" in g else "n/a") + " |")
pd.DataFrame(pm).to_csv(TAB / "per_machine.csv", index=False, float_format="%.4f")

# stage transitions
t_rows, t_md = arm_table(TRANS)
tp_rows, tp_md = pair_table(TRANS)
L += ["", f"## 5. Time to each stage transition: first eval where the eval pass rate of that stage is > 50%", "",
      f"Pass rate s→s+1 = (episodes reaching s+1) / (episodes reaching s) over the 32 eval episodes; counted only when ≥ {MIN_REACHED} episodes reached s.", "",
      "| Transition | baseline | fixed | floor |", "|---|---|---|---|"] + t_md + \
     ["", "| Transition | fixed − baseline | floor − baseline | floor − fixed |", "|---|---|---|---|"] + tp_md
pd.DataFrame(t_rows + tp_rows).to_csv(TAB / "stage_transitions.csv", index=False, float_format="%.4f")

# per-seed table
L += ["", "## 6. Per seed", "", "| Arm | Seed | Machine | AUC | to 50% | > 5% | 300k (32) | Test200 | t 0→1 | t 1→2 | t 2→3 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for _, r in M.iterrows():
    L.append(f"| {r.arm} | {r.seed} | {r.machine} | {fmt(r.auc, 'pct')} | {fmt(r.steps_to_50, 'k')} | {fmt(r.first_above_5, 'k')} | "
             f"{fmt(r.success_300k, 'pct')} | {fmt(r.get('test200', np.nan), 'pct')} | {fmt(r.t_pass0, 'k')} | {fmt(r.t_pass1, 'k')} | {fmt(r.t_pass2, 'k')} |")

# ------------------------------------------------------------------ figure 1: success curves
fig, ax = plt.subplots(figsize=(11, 6.2), constrained_layout=True)
ends = []
for a in ARMS:
    C = np.array([r["curve"] for r in runs if r["arm"] == a]) * 100
    for c in C:
        ax.plot(EVAL_GRID / 1e3, c, color=COLOR[a], lw=1, alpha=0.22)
    lo, hi = np.percentile(C[rng.integers(0, len(C), size=(N_BOOT, len(C)))].mean(1), [2.5, 97.5], axis=0)
    ax.fill_between(EVAL_GRID / 1e3, lo, hi, color=COLOR[a], alpha=0.18, lw=0)
    ax.plot(EVAL_GRID / 1e3, C.mean(0), color=COLOR[a], lw=3, label=LABEL[a])
    ends.append([C.mean(0)[-1], a])
ends.sort()
for j in range(1, len(ends)):
    ends[j].append(max(ends[j][0], (ends[j - 1][2] if len(ends[j - 1]) > 2 else ends[j - 1][0]) + 6))
ends[0].append(ends[0][0])
for v, a, y in ends:
    ax.annotate(f"{a} {v:.0f}%", (B / 1e3, v), xytext=(B / 1e3 + 5, y), textcoords="data", va="center",
                fontsize=13, color=COLOR[a], fontweight="bold")
ax.axhline(50, color=TEXT2, lw=1, ls=(0, (4, 4)))
ax.set_title("Eval success vs environment steps (mean of 5 seeds, 95% bootstrap CI)")
ax.set_xlabel("environment steps (thousands)"); ax.set_ylabel("success, 3-eval moving average (%)")
ax.set_xlim(0, 352); ax.set_ylim(-2, 102); ax.set_xticks(range(0, 301, 50))
ax.legend(loc="upper left")
save(fig, "fig1_success_curves")

# ------------------------------------------------------------------ figure 2: per-stage pass rates (training episodes)
names = ["stage 0→1: grasp cube A", "stage 1→2: cube A on cube B", "stage 2→3: release (success)"]
fig, axs = plt.subplots(1, 3, figsize=(17, 5.6), sharey=True, constrained_layout=True)
for s, ax in enumerate(axs):
    for a in ARMS:
        C = []
        for r in runs:
            if r["arm"] != a:
                continue
            t = r["t"]; v = t[f"train_pass_stage{s}"].values.astype(float).copy(); st = t.step.values
            v[t[f"train_reach_stage{s}"].values * t["train_stats_n_episodes"].values < MIN_REACHED - 1e-6] = np.nan
            ok = ~np.isnan(v)
            g = np.full(len(TRAIN_GRID), np.nan)
            if ok.any():
                g = np.interp(TRAIN_GRID, st[ok], v[ok], left=np.nan, right=v[ok][-1])
                g[np.isin(TRAIN_GRID, st[~ok])] = np.nan
            C.append(g)
        C = np.array(C) * 100
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore")
            bm = np.nanmean(C[rng.integers(0, len(C), size=(2000, len(C)))], axis=1)
            lo, hi = np.nanpercentile(bm, [2.5, 97.5], axis=0); mu = np.nanmean(C, 0)
        ax.fill_between(TRAIN_GRID / 1e3, lo, hi, color=COLOR[a], alpha=0.18, lw=0)
        ax.plot(TRAIN_GRID / 1e3, mu, color=COLOR[a], lw=2.6, label=a)
    ax.axhline(50, color=TEXT2, lw=1, ls=(0, (4, 4)))
    ax.set_title(names[s]); ax.set_xlabel("environment steps (thousands)"); ax.set_xticks(range(0, 301, 100))
axs[0].set_ylabel("pass rate over the last 64\ntraining episodes (%)"); axs[0].set_ylim(-2, 102)
axs[0].legend(loc="upper left")
save(fig, "fig2_stage_pass_rates")

# ------------------------------------------------------------------ figure 3: floor n3 and s_on
fl = sorted([r for r in runs if r["arm"] == "floor"], key=lambda r: r["seed"])
fig, axs = plt.subplots(1, 2, figsize=(16, 5.6), constrained_layout=True)
for j, r in enumerate(fl):
    t = r["t"].dropna(subset=["sampler_n3"])
    axs[0].plot(t.step / 1e3, t.sampler_n3, color=SEED_COLORS[j], lw=2.2, label=f"seed {r['seed']}")
    axs[1].plot(t.step / 1e3, t.sampler_s_on * 100, color=SEED_COLORS[j], lw=2.2, label=f"seed {r['seed']}")
for y, txt in ((97, "max 97"), (32, "min 32")):
    axs[0].axhline(y, color=TEXT2, lw=1, ls=(0, (4, 4)))
    axs[0].text(3, y + 1.5, txt, color=TEXT2, fontsize=12)
axs[0].set_title("n3: demo success chunks per batch (of 128)"); axs[0].set_ylim(25, 105)
axs[0].set_ylabel("n3 = clip(round(97 − 128·s_on), 32, 97)")
axs[1].set_title("s_on: online chunk starts at the success stage"); axs[1].set_ylim(-2, 60)
axs[1].set_ylabel("share of valid online chunk starts (%)")
for ax in axs:
    ax.set_xlabel("environment steps (thousands)"); ax.set_xlim(0, 300); ax.set_xticks(range(0, 301, 50))
axs[0].legend(loc="lower left", title="floor arm")
save(fig, "fig3_floor_n3_s_on")

# ------------------------------------------------------------------ figure 4: test200 per arm
if test is not None and "test200" in M:
    fig, ax = plt.subplots(figsize=(8.5, 5.6), constrained_layout=True)
    for i, a in enumerate(ARMS):
        v = M[M.arm == a].test200.dropna().values * 100
        if len(v) == 0:
            continue
        x = i + (np.arange(len(v)) - (len(v) - 1) / 2) * 0.09
        ax.scatter(x, v, color=COLOR[a], s=70, zorder=3, alpha=0.85)
        lo, hi = ci(boot_mean(v))
        ax.errorbar(i + 0.32, v.mean(), yerr=[[v.mean() - lo], [hi - v.mean()]], fmt="D", color=COLOR[a],
                    ms=10, capsize=6, lw=2.4, zorder=4)
        ax.text(i + 0.42, v.mean(), f"{v.mean():.1f}%" + ("" if len(v) == 5 else f"\n(n={len(v)})"), va="center",
                fontsize=13, color=COLOR[a], fontweight="bold")
    ax.set_xticks(range(3)); ax.set_xticklabels(ARMS); ax.set_xlim(-0.5, 2.9); ax.set_ylim(40, 100)
    ax.set_ylabel("success on 200 fixed test layouts (%)")
    ax.set_title("300k checkpoints: 200-episode test\n(dots: seeds; diamond: mean, 95% bootstrap CI)")
    save(fig, "fig4_test200")

# ------------------------------------------------------------------ figure 5: reward-model output on eval episodes
fig, axs = plt.subplots(1, 3, figsize=(17, 5.4), sharey=True, constrained_layout=True)
for s, ax in enumerate(axs):
    for a in ARMS:
        C = []
        for r in runs:
            if r["arm"] != a:
                continue
            e = r["e"]; v = e[f"dense_r_stage{s}_mean"].values.astype(float)
            v[e[f"dense_r_stage{s}_n"].values < 20] = np.nan
            ok = ~np.isnan(v)
            C.append(np.interp(EVAL_GRID, e.step.values[ok], v[ok], left=np.nan) if ok.sum() > 1 else np.full(len(EVAL_GRID), np.nan))
        C = np.array(C)
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore")
            ax.plot(EVAL_GRID / 1e3, np.nanmean(C, 0), color=COLOR[a], lw=2.6, label=a)
    ax.set_title(f"stage {s}"); ax.set_xlabel("environment steps (thousands)"); ax.set_xticks(range(0, 301, 100))
axs[0].set_ylabel("dense reward on the agent's eval states\n(mean of seeds)")
axs[0].legend(loc="upper left")
fig.suptitle("Reward-model output by stage (stage 3 = success is a constant 2.0 and not shown)", x=0.01, ha="left", fontsize=14, color=TEXT)
save(fig, "fig5_reward_model_by_stage")

# ------------------------------------------------------------------ figure 6: value anchor on demo states
va_path = OUT / "value_anchor.csv"
if va_path.exists():
    V = pd.read_csv(va_path)
    fig, axs = plt.subplots(1, 4, figsize=(19, 5.4), sharey=False, constrained_layout=True)
    va_rows = []
    for s, ax in enumerate(axs):
        for a in ARMS:
            g = V[V.arm == a].pivot_table(index="step", columns="seed", values=f"v_stage{s}")
            if g.empty:
                continue
            for c in g.columns:
                ax.plot(g.index / 1e3, g[c], color=COLOR[a], lw=1, alpha=0.3)
            ax.plot(g.index / 1e3, g.mean(1), color=COLOR[a], lw=2.8, marker="o", label=f"{a} (n={g.shape[1]})")
            for stp, val in g.mean(1).items():
                va_rows.append(dict(arm=a, stage=s, step=stp, mean_value=val, n_seeds=g.shape[1]))
        ax.set_title(["stage 0 (reach)", "stage 1 (grasped)", "stage 2 (A on B)", "stage 3 (success)"][s])
        ax.set_xlabel("checkpoint (thousand steps)"); ax.set_xticks([50, 100, 150, 200, 250, 300])
    axs[0].set_ylabel("predicted value V(s) = mean Q(z, μ(z))\non the 25 demo episodes")
    axs[3].legend(loc="lower right")
    save(fig, "fig6_value_on_demos")
    pd.DataFrame(va_rows).to_csv(TAB / "value_anchor_by_arm.csv", index=False, float_format="%.3f")
    W = V.pivot_table(index=["arm", "step"], values=[f"v_stage{s}" for s in range(4)], aggfunc=["mean", "count"])
    L += ["", "## 7. Value anchor: mean predicted value on demo states per stage (seeds averaged)", "",
          "| Arm | Checkpoint | n seeds | stage 0 | stage 1 | stage 2 | stage 3 (success) |", "|---|---|---|---|---|---|---|"]
    for (a, stp), r in W.iterrows():
        L.append(f"| {a} | {stp // 1000}k | {int(r[('count', 'v_stage3')])} | " +
                 " | ".join(f"{r[('mean', f'v_stage{s}')]:.2f}" for s in range(4)) + " |")
    L += ["", "Value at success states (stage 3): difference between arms per checkpoint, mean [95% bootstrap CI over seeds]", "",
          "| Checkpoint | fixed − baseline | floor − baseline | floor − fixed |", "|---|---|---|---|"]
    vd = []
    for stp in sorted(V.step.unique()):
        cells = []
        for a, b in [("fixed", "baseline"), ("floor", "baseline"), ("floor", "fixed")]:
            y = V[(V.arm == a) & (V.step == stp)].v_stage3.values; x = V[(V.arm == b) & (V.step == stp)].v_stage3.values
            if len(x) < 2 or len(y) < 2:
                cells.append("n/a"); continue
            lo, hi = ci(boot_mean(y) - boot_mean(x))
            vd.append(dict(step=stp, pair=f"{a}-{b}", n_a=len(y), n_b=len(x), diff=y.mean() - x.mean(), ci_lo=lo, ci_hi=hi))
            cells.append(f"{y.mean() - x.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] (n={len(y)} vs {len(x)})")
        L.append(f"| {stp // 1000}k | " + " | ".join(cells) + " |")
    pd.DataFrame(vd).to_csv(TAB / "value_anchor_success_diffs.csv", index=False, float_format="%.4f")

(OUT / "tables.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
print("figures:", sorted(p.name for p in FIG.iterdir()))
