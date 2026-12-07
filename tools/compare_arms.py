"""
Compare sampler arms (e.g. baseline vs fixed) over seeds, everything up to a step budget.

Usage (repo root):
    python tools/compare_arms.py OUT_DIR baseline=results/baseline fixed=results/fixed [--budget 300000]
    python tools/compare_arms.py experiments/arms/compare_3arms baseline=results/baseline fixed=results/fixed \
        floor=results/floor --primary floor-baseline:auc

Each arm directory holds one folder per seed named seed<N>_<machine> with eval.csv and train.csv.
Differences are reported for every pair of arms as <later arm> - <earlier arm> (2 arms: other - first).
--primary A-B:metric prints that pre-registered comparison first (it is also in the pair list).

Metrics per run (pre-registered in experiments/arms/README.md):
  steps_to_50      first eval step where the trailing 3-eval moving average of success is >= 50%
  auc              mean eval success over 0..budget (trapezoid on a 5k grid, linear interpolation)
  success_300k     success of the last eval at or before the budget (32 episodes)
  first_above_5    first eval step with success > 5% (i.e. >= 2 of 32 episodes)
Uncertainty: percentile bootstrap over seeds (10,000 resamples, fixed RNG seed). Differences resample
each arm independently. No significance tests: numbers and CIs only.

Writes OUT_DIR/summary.txt, per_seed_metrics.csv, arm_metrics.csv, success_curves.png,
pass_rates.png, and sampler_floor.png (n3 and s_on over time) if any run logs sampler_n3.
"""
import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ARM_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # validated categorical slots 1-4
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.titlecolor": TEXT, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})
N_BOOT, RNG_SEED, MA = 10_000, 0, 3
MIN_REACHED = 5  # pass rate s->s+1 shown only if >= this many of the last 64 training episodes reached s
METRICS = [  # key, label, kind
    ("steps_to_50", "Steps to 50% success (3-eval MA)", "steps"),
    ("auc", "AUC: mean success 0-300k", "pct"),
    ("success_300k", "Success at 300k (last eval <= 300k)", "pct"),
    ("first_above_5", "Steps to first eval > 5% success", "steps"),
]

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("arms", nargs="+", help="NAME=DIR, first is the reference arm")
ap.add_argument("--budget", type=int, default=300_000)
ap.add_argument("--primary", default=None, help="pre-registered comparison A-B:metric, e.g. floor-baseline:auc")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
B = a.budget
EVAL_GRID = np.arange(0, B + 1, 5000)
TRAIN_GRID = np.arange(1600, B + 1, 1600)
rng = np.random.default_rng(RNG_SEED)


def fmt(v, kind):
    if not np.isfinite(v):
        return "n/a"
    return f"{v / 1e3:.0f}k" if kind == "steps" else f"{v * 100:.1f}%"


def fmt_d(v, kind):
    if not np.isfinite(v):
        return "n/a"
    return f"{v / 1e3:+.0f}k" if kind == "steps" else f"{v * 100:+.1f} pts"


def boot_means(x, n=N_BOOT):
    """Bootstrap distribution of the mean of x (resampling seeds)."""
    x = np.asarray(x, float)
    return x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)


def ci(dist):
    return np.nanpercentile(dist, [2.5, 97.5])


# ------------------------------------------------------------------ load runs
runs = []  # dicts: arm, seed, machine, eval df, train df
for spec in a.arms:
    arm, d = spec.split("=", 1)
    for sd in sorted(Path(d).glob("seed*_*")):
        m = re.fullmatch(r"seed(\d+)_(\w+)", sd.name)
        if not m or not (sd / "eval.csv").exists():
            continue
        e = pd.read_csv(sd / "eval.csv")
        t = pd.read_csv(sd / "train.csv")
        runs.append(dict(arm=arm, seed=int(m.group(1)), machine=m.group(2), dir=str(sd),
                         e=e[e.step <= B + 100].reset_index(drop=True),
                         t=t[t.step <= B + 100].reset_index(drop=True),
                         full_last_step=int(e.step.max())))
arms = list(dict.fromkeys(r["arm"] for r in runs))
assert len(arms) >= 2, "need at least two arms"
ref = arms[0]

# ------------------------------------------------------------------ per-run metrics
rows = []
for r in runs:
    e = r["e"]; s = e.episode_success.values; st = e.step.values
    ma = pd.Series(s).rolling(MA, min_periods=MA).mean().values
    hit50 = np.nonzero(ma >= 0.5)[0]; hit5 = np.nonzero(s > 0.05)[0]
    r["ma_curve"] = np.interp(EVAL_GRID, st, pd.Series(s).rolling(MA, min_periods=1).mean().values)
    rows.append(dict(
        arm=r["arm"], seed=r["seed"], machine=r["machine"], n_evals=len(e), last_eval=int(st[-1]),
        steps_to_50=float(st[hit50[0]]) if len(hit50) else np.nan,
        auc=np.trapezoid(np.interp(EVAL_GRID, st, s), EVAL_GRID) / B,
        success_300k=float(s[-1]),
        first_above_5=float(st[hit5[0]]) if len(hit5) else np.nan,
    ))
M = pd.DataFrame(rows).sort_values(["arm", "seed"], key=lambda c: c.map(arms.index) if c.name == "arm" else c)
M.to_csv(out / "per_seed_metrics.csv", index=False, float_format="%.4f")

# ------------------------------------------------------------------ arm summary + differences
L = [f"Sampler arms: {' vs '.join(arms)}  (ms-stack-cube-semi, RGB; everything up to {B:,} env steps)",
     f"Seeds per arm: " + ", ".join(f"{k} n={int((M.arm == k).sum())}" for k in arms),
     f"CIs: 95% percentile bootstrap over seeds, {N_BOOT:,} resamples. No significance tests.", ""]
arm_rows = []
L.append("1) PER-ARM METRICS: mean [95% bootstrap CI]  (min - max)")
for key, label, kind in METRICS:
    L.append(f"  {label}")
    for k in arms:
        v = M[M.arm == k][key].dropna().values
        lo, hi = ci(boot_means(v))
        arm_rows.append(dict(metric=key, arm=k, n=len(v), mean=v.mean(), ci_lo=lo, ci_hi=hi,
                             min=v.min(), max=v.max(), sd=v.std(ddof=1)))
        L.append(f"    {k:10s} {fmt(v.mean(), kind):>7s}  [{fmt(lo, kind)}, {fmt(hi, kind)}]"
                 f"   ({fmt(v.min(), kind)} - {fmt(v.max(), kind)})")
L.append("")
pairs = [(arms[j], arms[i]) for i in range(len(arms)) for j in range(i + 1, len(arms))]  # (later, earlier)
diffs = {}  # (k, base, metric) -> (mean diff, lo, hi)
for k, base in pairs:
    for key, label, kind in METRICS:
        x = M[M.arm == base][key].dropna().values; y = M[M.arm == k][key].dropna().values
        lo, hi = ci(boot_means(y) - boot_means(x))
        diffs[(k, base, key)] = (y.mean() - x.mean(), lo, hi)
        arm_rows.append(dict(metric=key, arm=f"{k}-{base}", n=len(y), mean=y.mean() - x.mean(),
                             ci_lo=lo, ci_hi=hi, min=np.nan, max=np.nan, sd=np.nan))
if a.primary:
    pk, pkey = a.primary.split(":"); pa, pb = pk.split("-")
    label, kind = next((lb, kd) for kk, lb, kd in METRICS if kk == pkey)
    m, lo, hi = diffs[(pa, pb, pkey)]
    L[4:4] = [f"0) PRE-REGISTERED PRIMARY COMPARISON: {pa} - {pb}, {label}",
              f"     {fmt_d(m, kind)}  [95% bootstrap CI {fmt_d(lo, kind)}, {fmt_d(hi, kind)}]"
              f"   ({pa} {fmt(M[M.arm == pa][pkey].mean(), kind)} vs {pb} {fmt(M[M.arm == pb][pkey].mean(), kind)})", ""]
L.append("2) DIFFERENCES BETWEEN ARMS: mean difference [95% bootstrap CI]")
for k, base in pairs:
    for key, label, kind in METRICS:
        m, lo, hi = diffs[(k, base, key)]
        L.append(f"  {k} - {base}  {label:38s} {fmt_d(m, kind):>10s}  [{fmt_d(lo, kind)}, {fmt_d(hi, kind)}]")
pd.DataFrame(arm_rows).to_csv(out / "arm_metrics.csv", index=False, float_format="%.4f")

L += ["", "3) PER-SEED (machine: shilpitha = RTX 5070 Laptop, vivek = RTX 5060 8 GB, runpod = RunPod Secure RTX 4090)"]
L.append(f"  {'arm':10s} {'seed':>4s} {'machine':10s} {'to 50%':>7s} {'AUC':>6s} {'@300k':>6s} {'>5%':>6s}  note")
for _, r in M.iterrows():
    note = ""
    run = next(x for x in runs if x["arm"] == r.arm and x["seed"] == r.seed)
    if run["full_last_step"] > B + 100:
        note = f"ran to {run['full_last_step'] // 1000}k; cut at {B // 1000}k (last eval used: {r.last_eval:,})"
    L.append(f"  {r.arm:10s} {r.seed:4d} {r.machine:10s} {fmt(r.steps_to_50, 'steps'):>7s} {fmt(r.auc, 'pct'):>6s}"
             f" {fmt(r.success_300k, 'pct'):>6s} {fmt(r.first_above_5, 'steps'):>6s}  {note}")
L += ["", "  Mean per machine per arm:"]
L.append(f"  {'arm':10s} {'machine':10s} {'n':>2s} {'to 50%':>7s} {'AUC':>6s} {'@300k':>6s} {'>5%':>6s}")
for k in arms:
    for mach, g in M[M.arm == k].groupby("machine"):
        L.append(f"  {k:10s} {mach:10s} {len(g):2d} {fmt(g.steps_to_50.mean(), 'steps'):>7s} {fmt(g.auc.mean(), 'pct'):>6s}"
                 f" {fmt(g.success_300k.mean(), 'pct'):>6s} {fmt(g.first_above_5.mean(), 'steps'):>6s}")

# ------------------------------------------------------------------ sampler sanity (arms that log sampler_*)
L += ["", "4) SAMPLER SANITY (runs that log sampler_* columns)"]
for r in runs:
    t = r["t"]
    if "sampler_w0" not in t.columns:
        continue
    W = t[[f"sampler_w{k}" for k in range(4)]].values
    H = t[[f"sampler_hist{k}" for k in range(4)]].values
    # sampler_hist[t] counts the batches drawn under the weights logged in the previous row
    ok = np.nonzero(H[1:].sum(1) > 0)[0] + 1
    dev = np.abs(H[ok] - W[ok - 1])
    line = (f"  {r['arm']:8s} seed {r['seed']} ({r['machine']:9s}): |sum w - 1| <= {np.abs(W.sum(1) - 1).max():.0e};"
            f" w in [{W.min():.3f}, {W.max():.3f}]; mean sampled hist " + "/".join(f"{x * 100:.1f}" for x in H[ok].mean(0)) +
            f"% over {len(ok)} rows; |hist - previous w| mean {dev.mean() * 100:.2f}, max {dev.max() * 100:.2f} pts")
    if "sampler_n3" in t.columns:
        f = t.dropna(subset=["sampler_n3"])
        f = f[f.sampler_n_episodes >= 64]  # warmup (< window = 64 episodes) uses natural proportions
        want = np.clip(np.floor(97 - 128 * f.sampler_s_on.values + 0.5), 32, 97)
        line += (f"; n3 = formula in {int((f.sampler_n3.values == want).sum())}/{len(f)} rows after warmup,"
                 f" w3 = n3/128 to {np.abs(f.sampler_w3.values - f.sampler_n3.values / 128).max():.0e},"
                 f" n3 {int(f.sampler_n3.iloc[0])} -> {int(f.sampler_n3.min())} (min) -> {int(f.sampler_n3.iloc[-1])} (end)")
    L.append(line)
no_sampler = [f"{r['arm']} seed {r['seed']}" for r in runs if "sampler_w0" not in r["t"].columns]
if no_sampler:
    L.append(f"  no sampler_* columns (original EnsembleBuffer path): {len(no_sampler)} runs ({', '.join(sorted(set(r.split()[0] for r in no_sampler)))})")

L += ["", "Notes:",
      "- Bootstrap CIs over 5 seeds are approximate (few resampling units); read them as uncertainty ranges.",
      "- Eval success has ~+-7.5 pts binomial noise per eval (32 episodes); the 3-eval MA reduces it.",
      "- Training pass rates (pass_rates.png) come from the last 64 training episodes, logged every 1,600 steps;",
      f"  a rate is hidden where fewer than {MIN_REACHED} of those 64 episodes reached the stage.",
      "- success_curves.png end labels are the 3-eval moving average at 300k, not the single last eval."]
(out / "summary.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))

# ------------------------------------------------------------------ plot 1: success curves
fig, ax = plt.subplots(figsize=(9, 5.2), constrained_layout=True)
end_labels = []
for i, k in enumerate(arms):
    C = np.array([r["ma_curve"] for r in runs if r["arm"] == k]) * 100
    for c in C:
        ax.plot(EVAL_GRID / 1e3, c, color=ARM_COLORS[i], lw=0.9, alpha=0.28)
    bm = C[rng.integers(0, len(C), size=(N_BOOT, len(C)))].mean(1)
    lo, hi = np.percentile(bm, [2.5, 97.5], axis=0)
    ax.fill_between(EVAL_GRID / 1e3, lo, hi, color=ARM_COLORS[i], alpha=0.18, lw=0)
    ax.plot(EVAL_GRID / 1e3, C.mean(0), color=ARM_COLORS[i], lw=2.4, label=f"{k} (mean of {len(C)} seeds)")
    end_labels.append((C.mean(0)[-1], k))
ends = sorted(end_labels)  # spread the end labels so they do not overlap
for j, (v, k) in enumerate(ends):
    y = max(v, ends[j - 1][2] + 5) if j else v
    ends[j] = (v, k, y)
    ax.annotate(f"{k} {v:.0f}%", (B / 1e3, v), xytext=(B / 1e3 + 4, y), textcoords="data",
                va="center", fontsize=9, color=TEXT)
ax.axhline(50, color=TEXT2, lw=0.8, ls=(0, (3, 3)))
ax.set_title(f"Eval success vs env steps: {' vs '.join(arms)}")
ax.set_xlabel("env steps (k)"); ax.set_ylabel("% success (3-eval moving average)")
ax.set_xlim(0, B / 1e3 * 1.16); ax.set_ylim(-2, 102)
ax.legend(loc="upper left", title="bold: mean; band: 95% bootstrap CI;\nfaint: individual seeds",
          title_fontsize=8.5, fontsize=9, alignment="left")
fig.savefig(out / "success_curves.png", dpi=130, facecolor="white")

# ------------------------------------------------------------------ plot 2: training pass rates
fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True, constrained_layout=True)
for s, ax in enumerate(axs):
    for i, k in enumerate(arms):
        C = []
        for r in runs:
            if r["arm"] != k:
                continue
            t = r["t"]; v = t[f"train_pass_stage{s}"].values.astype(float).copy(); st = t.step.values
            n_reached = t[f"train_reach_stage{s}"].values * t["train_stats_n_episodes"].values
            v[n_reached < MIN_REACHED - 1e-6] = np.nan  # too few episodes reached stage s to say anything
            g = np.full(len(TRAIN_GRID), np.nan)
            ok = ~np.isnan(v)
            if ok.any():  # undefined (no episode reached stage s) stays NaN
                g = np.interp(TRAIN_GRID, st[ok], v[ok], left=np.nan, right=v[ok][-1])
                g[np.isin(TRAIN_GRID, st[~ok])] = np.nan
            C.append(g)
        C = np.array(C) * 100
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore")
            bm = np.nanmean(C[rng.integers(0, len(C), size=(2000, len(C)))], axis=1)
            lo, hi = np.nanpercentile(bm, [2.5, 97.5], axis=0)
            mu = np.nanmean(C, 0)
        ax.fill_between(TRAIN_GRID / 1e3, lo, hi, color=ARM_COLORS[i], alpha=0.18, lw=0)
        ax.plot(TRAIN_GRID / 1e3, mu, color=ARM_COLORS[i], lw=2, label=k)
    ax.set_title(f"Pass rate stage {s} → {s + 1}")
    ax.set_xlabel("env steps (k)")
    if s == 0:
        ax.set_ylabel("% of training episodes that reached\nstage s and went on to s+1 (last 64)")
axs[0].legend(loc="upper left")
fig.suptitle(f"Training-episode pass rates (last 64 episodes): mean over seeds, band = 95% bootstrap CI; "
             f"hidden where < {MIN_REACHED} of the 64 episodes reached stage s", x=0.01, ha="left",
             fontsize=10, color=TEXT)
axs[0].set_ylim(-2, 102)
fig.savefig(out / "pass_rates.png", dpi=130, facecolor="white")
print(out / "success_curves.png"); print(out / "pass_rates.png")

# ------------------------------------------------------------------ plot 3: success floor (n3, s_on) over time
fl = [r for r in runs if "sampler_n3" in r["t"].columns]
if fl:
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), constrained_layout=True)
    SEED_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#9b59b6"]
    for j, r in enumerate(sorted(fl, key=lambda x: x["seed"])):
        t = r["t"].dropna(subset=["sampler_n3"])
        c = SEED_COLORS[j % len(SEED_COLORS)]
        axs[0].plot(t.step / 1e3, t.sampler_n3, color=c, lw=1.6, label=f"{r['arm']} seed {r['seed']}")
        axs[1].plot(t.step / 1e3, t.sampler_s_on * 100, color=c, lw=1.6, label=f"{r['arm']} seed {r['seed']}")
    for y in (97, 32):
        axs[0].axhline(y, color=TEXT2, lw=0.8, ls=(0, (3, 3)))
    axs[0].set_title("n3: demo success-stage chunks per batch (of 128)")
    axs[0].set_ylabel("n3  (= clip(round(97 - 128 s_on), 32, 97))"); axs[0].set_ylim(25, 102)
    axs[1].set_title("s_on: share of online chunk starts at the success stage")
    axs[1].set_ylabel("% of valid online chunk starts"); axs[1].set_ylim(-2, 62)
    for ax in axs:
        ax.set_xlabel("env steps (k)"); ax.set_xlim(0, B / 1e3)
    axs[0].legend(loc="lower left", fontsize=9)
    fig.savefig(out / "sampler_floor.png", dpi=130, facecolor="white")
    print(out / "sampler_floor.png")
