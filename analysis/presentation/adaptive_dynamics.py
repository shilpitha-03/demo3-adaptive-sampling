"""
What the adaptive "floor" sampler did during training (analysis only; reads results/, no training).

Timeline per floor seed, one row per logged interval (every 1,600 env steps = 400 updates; the
first interval with draws, ending at 17,600, also holds the 4,000-update seed burst at 16,000):
  logged (train.csv):  sampler_s_on, sampler_p0..2, sampler_n3, sampler_w0..3 (weights in force
                       for the NEXT interval), sampler_hist0..3 (stage shares of the chunks drawn in
                       the interval ending at this row, i.e. under the previous row's weights),
                       sampler_reuse0..3 (cumulative draws / pool size)
  derived:             draws per interval = sum_k diff(reuse_k) * pool_k; chunk counts = hist * draws
  recomputed (check):  n3 = clip(round_half_up(97 - 128 s_on), 32, 97); w_0..2 = (1 - n3/128) f_k / sum f,
                       f_k = (1 - p_k) + 0.05  (stage_sampler.py:76-79, 67-73, 191-202)
Natural composition = stage shares of the 2,450 valid demo chunk starts (what uniform sampling,
i.e. baseline, gives): pools 109 / 80 / 397 / 1,864.

Usage (repo root): python analysis/presentation/adaptive_dynamics.py
Writes analysis/presentation/adaptive_dynamics_numbers.md, tables/adaptive_*.csv,
figures/fig8_floor_composition, fig9_floor_p_w, fig10_floor_tvd (.png + .pdf).
"""
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "demo3"))
from storage.stage_sampler import adaptive_weights, floor_n3  # noqa: E402  (the exact training code)

OUT = REPO / "analysis" / "presentation"
FIG, TAB = OUT / "figures", OUT / "tables"
B, NS, K = 300_000, 128, 3
POOL = np.array([109, 80, 397, 1864])
W_NAT = POOL / POOL.sum()
UPD_PER_ROW = 400  # 1,600 env steps / 16 envs * (16 / steps_per_update 4)
STAGE_COL = ["#c9a227", "#8e44ad", "#d6336c", "#5c6670"]
STAGE_NAME = ["stage 0 (reach)", "stage 1 (grasped)", "stage 2 (A on B)", "stage 3 (success)"]
TH_COL = {"5%": "#999999", "25%": "#666666", "50%": "#222222"}
rng = np.random.default_rng(0)
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.grid": True, "grid.color": "#e6e6e6", "axes.edgecolor": "#cccccc",
                     "legend.frameon": False, "savefig.dpi": 200, "pdf.fonttype": 42})


def load(arm):
    runs = {}
    for sd in sorted((REPO / "results" / arm).glob("seed*_*")):
        m = re.fullmatch(r"seed(\d+)_(\w+)", sd.name)
        if m:
            e = pd.read_csv(sd / "eval.csv"); t = pd.read_csv(sd / "train.csv")
            runs[int(m.group(1))] = (e[e.step <= B + 100].reset_index(drop=True), t[t.step <= B + 100].reset_index(drop=True))
    return runs


FL, BL = load("floor"), load("baseline")
assert len(FL) == 5 and len(BL) == 5


def thresholds(e):
    s, st = e.episode_success.values, e.step.values
    ma = pd.Series(s).rolling(3, min_periods=3).mean().values
    f = lambda arr, th: float(st[np.nonzero(arr >= th)[0][0]]) if (arr >= th).any() else np.nan
    return {"5%": float(st[np.nonzero(s > 0.05)[0][0]]) if (s > 0.05).any() else np.nan,  # pre-registered: single eval > 5%
            "25%": f(ma, 0.25), "50%": f(ma, 0.5)}                                           # 3-eval moving average


def eval_pass(e):
    """Eval pass rates p_k = reach(k+1)/reach(k) (32 episodes); NaN if < 5 episodes reached k."""
    reach = np.column_stack([np.ones(len(e))] + [e[f"stage_{k}_success"].values for k in (1, 2, 3)])
    out = np.full((len(e), K), np.nan)
    for k in range(K):
        ok = reach[:, k] * 32 >= 5
        out[ok, k] = reach[ok, k + 1] / reach[ok, k]
    return out


# ------------------------------------------------------------------ timelines
TL, SUM = {}, []
for seed, (e, t) in FL.items():
    d = pd.DataFrame({"step": t.step.values, "n_ep": t.sampler_n_episodes.values, "s_on": t.sampler_s_on.values,
                      "n3": t.sampler_n3.values})
    for k in range(K):
        d[f"p{k}"] = t[f"sampler_p{k}"].values
    for k in range(K + 1):
        d[f"w{k}"] = t[f"sampler_w{k}"].values
        d[f"hist{k}"] = t[f"sampler_hist{k}"].values
        d[f"reuse{k}"] = t[f"sampler_reuse{k}"].values
    # draws per interval from the cumulative reuse counters, then actual chunk counts per stage
    dr = sum(np.diff(np.r_[0.0, d[f"reuse{k}"].values]) * POOL[k] for k in range(K + 1))
    d["draws"] = np.round(dr).astype(int)
    for k in range(K + 1):
        d[f"cnt{k}"] = d[f"hist{k}"] * d["draws"]
    # recompute n3 and w from the logged inputs with the training code (check)
    post = d.n_ep >= 64
    d["n3_rec"] = [floor_n3(s) if ok else np.nan for s, ok in zip(d.s_on, post)]
    wr = np.array([adaptive_weights([r.p0, r.p1, r.p2], r.n3_rec / NS, 0.0, 0.05) if ok else W_NAT
                   for r, ok in zip(d.itertuples(), post)])
    d["w_rec_maxerr"] = np.abs(wr - d[[f"w{k}" for k in range(K + 1)]].values).max(1)
    W = d[[f"w{k}" for k in range(K + 1)]].values
    d["tvd"] = 0.5 * np.abs(W - W_NAT).sum(1)                 # composition in force (expected)
    H = d[[f"hist{k}" for k in range(K + 1)]].values
    d["tvd_actual"] = np.where(d.draws > 0, 0.5 * np.abs(H - W_NAT).sum(1), np.nan)
    d["realloc"] = 0.5 * np.abs(d[[f"cnt{k}" for k in range(K + 1)]].values - np.outer(d.draws, W_NAT)).sum(1)
    d["realloc_s3"] = np.maximum(0, d.draws * W_NAT[3] - d.cnt3)  # success chunks removed by the floor
    W02 = W[:, :K]
    d["top02"] = W02.argmax(1)
    d["top_all"] = W.argmax(1)
    d["ratio02"] = W02.max(1) / W02.min(1)
    d["ratio_all"] = W.max(1) / W.min(1)
    TL[seed] = d

    th = thresholds(e)
    ep = eval_pass(e)
    warm_end = int(d.step[post].iloc[0])
    first_upd = int(d.step[d.draws > 0].iloc[0]) - 1600  # draws first appear in the row after the burst
    act = d[d.step >= first_upd]
    first = lambda c, v: float(act.step[act[c] > v].iloc[0]) if (act[c] > v).any() else np.nan
    # phases by the end step of each interval
    ph = np.where(d.step <= th["5%"], "before >5%", np.where(d.step <= th["50%"], "5% to 50%", "after 50%"))
    d["phase"] = ph
    # bottleneck vs top-weighted stage at each eval
    match, match_tr, nmatch = [], [], 0
    for i, s in enumerate(e.step.values):
        if s < first_upd or np.all(np.isnan(ep[i])):
            continue
        row = d[d.step <= s].iloc[-1]
        bott = int(np.nanargmin(ep[i]))
        match.append((s, int(row.top02), bott, int(row.top02) == bott, ph[d.step <= s][-1]))
        trp = np.array([t.loc[t.step <= s, f"train_pass_stage{k}"].iloc[-1] for k in range(K)])
        if not np.all(np.isnan(trp)):
            match_tr.append(int(row.top02) == int(np.nanargmin(trp)))
    mt = pd.DataFrame(match, columns=["step", "top", "bottleneck", "match", "phase"])
    mt.to_csv(TAB / f"adaptive_bottleneck_seed{seed}.csv", index=False)
    a2 = act[act.step >= first_upd]
    SUM.append(dict(
        seed=seed, warmup_end=warm_end, first_update=first_upd,
        tvd_first=float(act.tvd.iloc[0]), tvd_gt05=first("tvd", 0.05), tvd_gt10=first("tvd", 0.10),
        tvd_gt25=first("tvd", 0.25), tvd_gt50=first("tvd", 0.50), tvd_max=float(act.tvd.max()),
        step_tvd_max=float(act.step[act.tvd.idxmax()]),
        n3_first_below97=float(act.step[act.n3 < 97].iloc[0]) if (act.n3 < 97).any() else np.nan,
        succ5=th["5%"], succ25=th["25%"], succ50=th["50%"],
        **{f"realloc_{p}": float(d.realloc[ph == p].sum()) for p in ("before >5%", "5% to 50%", "after 50%")},
        **{f"draws_{p}": float(d.draws[ph == p].sum()) for p in ("before >5%", "5% to 50%", "after 50%")},
        **{f"realloc_s3_{p}": float(d.realloc_s3[ph == p].sum()) for p in ("before >5%", "5% to 50%", "after 50%")},
        rank_switches=int((np.diff(a2.top02.values) != 0).sum()), n_rows=len(a2),
        top_share={k: float((a2.top02 == k).mean()) for k in range(K)},
        top_all_share={k: float((a2.top_all == k).mean()) for k in range(K + 1)},
        match_eval=float(mt.match.mean()), n_eval=len(mt),
        match_eval_by_phase={p: (float(g.match.mean()), len(g)) for p, g in mt.groupby("phase")},
        match_train=float(np.mean(match_tr)),
        ratio02_med=float(a2.ratio02.median()), ratio02_q=(float(a2.ratio02.quantile(0.1)), float(a2.ratio02.quantile(0.9))),
        ratio_all_med=float(a2.ratio_all.median()),
        n3_maxerr=float(np.nanmax(np.abs(d.n3[post] - d.n3_rec[post]))), w_maxerr=float(d.w_rec_maxerr.max()),
        draws_total=int(d.draws.sum()),
    ))
    d.to_csv(TAB / f"adaptive_timeline_seed{seed}.csv", index=False, float_format="%.5f")
S = pd.DataFrame(SUM).set_index("seed")

# ------------------------------------------------------------------ replay per chunk (f)
rep_rows = []
for seed, d in TL.items():
    a = d[d.draws > 0]
    W = a[[f"w{k}" for k in range(K + 1)]].values
    per10k = NS * W / POOL * 1e4  # replays of each chunk of stage k per 10k updates, under the weights in force
    top = a.top02.values
    rep_rows.append(dict(seed=seed, **{f"mean_rep_s{k}": per10k[:, k].mean() for k in range(K + 1)},
                         top02_rep_mean=float(per10k[np.arange(len(a)), top].mean()),
                         top02_rep_max=float(per10k[np.arange(len(a)), top].max())))
REP = pd.DataFrame(rep_rows).set_index("seed")
BASE_REP = NS / POOL.sum() * 1e4  # uniform: every chunk the same

# ------------------------------------------------------------------ lagged correlation (g)
LAGS = (9_600, 19_200, 28_800)  # 6, 12, 18 logged intervals (~10k, 20k, 30k steps)
lag_rows = []
bt = {s: t for s, (_, t) in BL.items()}


def pass_series(t, k):
    v = t[f"train_pass_stage{k}"].values.astype(float)
    v[t[f"train_reach_stage{k}"].values * t["train_stats_n_episodes"].values < 5] = np.nan
    return pd.Series(v, index=t.step.values)


for k in range(K):
    bser = pd.concat([pass_series(t, k) for t in bt.values()], axis=1)
    for L in LAGS:
        xs, ys, seeds = [], [], []
        for seed, (e, t) in FL.items():
            d = TL[seed]; fser = pass_series(t, k)
            for _, r in d[d.draws > 0].iterrows():
                s0, s1 = r.step, r.step + L
                if s1 > B or s0 not in fser.index or s1 not in fser.index:
                    continue
                df = fser[s1] - fser[s0]
                db = (bser.loc[s1] - bser.loc[s0]).mean() if s1 in bser.index else np.nan
                if np.isnan(df) or np.isnan(db):
                    continue
                xs.append((r[f"w{k}"] - W_NAT[k]) * NS); ys.append(df - db); seeds.append(seed)
        xs, ys, seeds = map(np.asarray, (xs, ys, seeds))
        rho = stats.spearmanr(xs, ys).statistic if len(xs) > 5 else np.nan
        bs = []
        us = np.unique(seeds)
        if len(us) < 2:
            continue
        for _ in range(2000):
            pick = rng.choice(us, len(us))
            idx = np.concatenate([np.nonzero(seeds == s)[0] for s in pick])
            bs.append(stats.spearmanr(xs[idx], ys[idx]).statistic)
        hi_m = ys[xs >= np.quantile(xs, 2 / 3)].mean(); lo_m = ys[xs <= np.quantile(xs, 1 / 3)].mean()
        lag_rows.append(dict(stage=k, lag=L, n=len(xs), spearman=rho, ci_lo=np.nanpercentile(bs, 2.5),
                             ci_hi=np.nanpercentile(bs, 97.5), excess_chunks_mean=xs.mean(),
                             rel_gain_top_tercile=hi_m, rel_gain_bottom_tercile=lo_m))
LAG = pd.DataFrame(lag_rows)

# Placebo for (g): the same statistic where no reweighting happened. x = f_k / sum(f) from a run's own
# training pass rates (the sampler's stage-0..2 split, prior 0.5 when undefined); y = its gain over the
# next L steps minus the mean gain of the reference baseline seeds (for a baseline seed: the other 4).
# Floor is recomputed with the same x so the two are comparable.
def f_share(t, k):
    P = np.column_stack([t[f"train_pass_stage{j}"].values for j in range(K)]).astype(float)
    P = np.where(np.isnan(P), 0.5, P)
    f = 1 - P + 0.05
    return pd.Series(f[:, k] / f.sum(1), index=t.step.values)


def lag_rho(runs, refs_for, k, L):
    xs, ys, sd = [], [], []
    for seed, t in runs.items():
        fs, x = pass_series(t, k), f_share(t, k)
        ref = pd.concat([pass_series(bt[r], k) for r in refs_for(seed)], axis=1)
        for s0 in t.step.values:
            s1 = s0 + L
            if s0 < 16_000 or s1 > B or s1 not in fs.index or s1 not in ref.index:
                continue
            dy = fs[s1] - fs[s0]; db = (ref.loc[s1] - ref.loc[s0]).mean()
            if np.isfinite(dy) and np.isfinite(db):
                xs.append(x[s0]); ys.append(dy - db); sd.append(seed)
    xs, ys, sd = map(np.asarray, (xs, ys, sd))
    us = np.unique(sd); bs = []
    for _ in range(2000):
        pick = rng.choice(us, len(us)); idx = np.concatenate([np.nonzero(sd == u)[0] for u in pick])
        bs.append(stats.spearmanr(xs[idx], ys[idx]).statistic)
    return stats.spearmanr(xs, ys).statistic, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5), len(xs)


plc_rows = []
for k in range(K):
    for L in LAGS:
        rf = lag_rho({s: t for s, (_, t) in FL.items()}, lambda s: list(bt), k, L)
        rb = lag_rho(bt, lambda s: [r for r in bt if r != s], k, L)
        plc_rows.append(dict(stage=k, lag=L, floor_rho=rf[0], floor_lo=rf[1], floor_hi=rf[2],
                             placebo_baseline_rho=rb[0], placebo_lo=rb[1], placebo_hi=rb[2], n_floor=rf[3], n_base=rb[3]))
PLC = pd.DataFrame(plc_rows)
PLC.to_csv(TAB / "adaptive_lagged_placebo.csv", index=False, float_format="%.4f")

# ------------------------------------------------------------------ tables out
S.drop(columns=["top_share", "top_all_share", "match_eval_by_phase", "ratio02_q"]).to_csv(TAB / "adaptive_summary.csv", float_format="%.4f")
REP.to_csv(TAB / "adaptive_replay.csv", float_format="%.1f")
LAG.to_csv(TAB / "adaptive_lagged.csv", index=False, float_format="%.4f")

k_ = lambda v: "n/a" if not np.isfinite(v) else f"{v / 1e3:.1f}k"
L = ["# Adaptive (floor) sampler dynamics: numbers", "", "Generated by `adaptive_dynamics.py`. Steps are environment steps. "
     f"Natural (baseline) composition per 128-chunk batch: {' / '.join(f'{x:.1f}' for x in W_NAT * NS)} (stages 0/1/2/3).", "",
     "## Checks", "",
     f"- Logged n3 equals the recomputed n3 in every post-warmup row: max |diff| = {S.n3_maxerr.max():.0f}.",
     f"- Logged w_0..3 equal the weights recomputed from the logged p_k and n3 with the training code: max |diff| = {S.w_maxerr.max():.1e}.",
     f"- Demo chunks drawn per seed over 0-300k: {', '.join(f'{v:,}' for v in S.draws_total)} (= {S.draws_total.iloc[0] // NS:,} updates × 128).", "",
     "## a, b. Warmup, first deviation, TVD from natural; success thresholds", "",
     "| Seed | Warmup ends | First update | TVD at first update | TVD > 0.05 | > 0.10 | > 0.25 | > 0.50 | max TVD (at) | n3 first < 97 | success > 5% | MA ≥ 25% | MA ≥ 50% |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for s, r in S.iterrows():
    L.append(f"| {s} | {k_(r.warmup_end)} | {k_(r.first_update)} | {r.tvd_first:.3f} | {k_(r.tvd_gt05)} | {k_(r.tvd_gt10)} | {k_(r.tvd_gt25)} | "
             f"{k_(r.tvd_gt50)} | {r.tvd_max:.3f} ({k_(r.step_tvd_max)}) | {k_(r.n3_first_below97)} | {k_(r.succ5)} | {k_(r.succ25)} | {k_(r.succ50)} |")
L += ["", "## c. Demo chunks moved away from the natural split, by phase", "",
      "Moved = ½ Σ_k |actual chunks of stage k − natural share × chunks drawn|, from the logged sampled histograms. "
      "In brackets: share of all demo chunks drawn in that phase. 'of which success chunks removed' = natural stage-3 chunks not drawn because of the floor.", "",
      "| Seed | before first eval > 5% | 5% → 50% | after 50% | total | of which success chunks removed (before / mid / after) |", "|---|---|---|---|---|---|"]
for s, r in S.iterrows():
    cells = [f"{r[f'realloc_{p}'] / 1e6:.2f}M ({r[f'realloc_{p}'] / max(r[f'draws_{p}'], 1) * 100:.1f}%)" for p in ("before >5%", "5% to 50%", "after 50%")]
    tot = sum(r[f"realloc_{p}"] for p in ("before >5%", "5% to 50%", "after 50%"))
    L.append(f"| {s} | " + " | ".join(cells) + f" | {tot / 1e6:.2f}M ({tot / r.draws_total * 100:.1f}%) | "
             + " / ".join(f"{r[f'realloc_s3_{p}'] / 1e6:.2f}M" for p in ("before >5%", "5% to 50%", "after 50%")) + " |")
L += ["", "## d. Top-weighted stage (among 0-2) vs bottleneck", "",
      "Bottleneck = stage with the lowest eval pass rate (32 episodes; a stage counts only if ≥ 5 episodes reached it). "
      "'match (train)' uses the training pass rates the sampler itself sees.", "",
      "| Seed | rank switches (logged intervals) | time top = 0 / 1 / 2 | top overall incl. stage 3: 0/1/2/3 | match (eval) | by phase (eval) | match (train) |", "|---|---|---|---|---|---|---|"]
for s, r in S.iterrows():
    L.append(f"| {s} | {r.rank_switches} of {r.n_rows} | " + " / ".join(f"{r.top_share[k] * 100:.0f}%" for k in range(K)) + " | "
             + " / ".join(f"{r.top_all_share[k] * 100:.0f}%" for k in range(K + 1)) + f" | {r.match_eval * 100:.0f}% of {r.n_eval} evals | "
             + "; ".join(f"{p}: {m * 100:.0f}% (n={n})" for p, (m, n) in sorted(r.match_eval_by_phase.items())) + f" | {r.match_train * 100:.0f}% |")
L += ["", "## e. Flatness: max/min weight ratio", "",
      "| Seed | stages 0-2: median [10th, 90th pct] | all four stages: median |", "|---|---|---|"]
for s, r in S.iterrows():
    L.append(f"| {s} | {r.ratio02_med:.2f} [{r.ratio02_q[0]:.2f}, {r.ratio02_q[1]:.2f}] | {r.ratio_all_med:.1f} |")
L += ["", "## f. Chunk pools and replay per chunk", "",
      f"Pools of valid chunk starts (25 demos × 98): stage 0 = {POOL[0]}, stage 1 = {POOL[1]}, stage 2 = {POOL[2]}, stage 3 = {POOL[3]}. "
      f"Baseline (uniform): every chunk is replayed {BASE_REP:.0f} times per 10k updates.", "",
      "| Seed | replays per chunk per 10k updates, mean over training: s0 / s1 / s2 / s3 | top-weighted stage (0-2): mean, max |", "|---|---|---|"]
for s, r in REP.iterrows():
    L.append(f"| {s} | " + " / ".join(f"{r[f'mean_rep_s{k}']:.0f}" for k in range(K + 1)) + f" | {r.top02_rep_mean:.0f}, {r.top02_rep_max:.0f} "
             f"({r.top02_rep_mean / BASE_REP:.1f}× and {r.top02_rep_max / BASE_REP:.1f}× baseline) |")
L += ["", "## g. Lagged effect: extra weight on stage k vs that stage's later pass-rate gain, relative to baseline", "",
      "x = floor's chunks of stage k per batch minus natural; y = floor's gain in training pass rate of stage k over the next L steps minus the "
      "mean gain of the 5 baseline seeds over the same window. Pooled over the 5 floor seeds and all logged intervals; Spearman ρ with a "
      "bootstrap CI over floor seeds. Overlapping windows, so n overstates the independent information.", "",
      "| Stage | Lag | n | mean extra chunks | Spearman ρ [95% CI] | mean y, top third of x | mean y, bottom third of x |", "|---|---|---|---|---|---|---|"]
for _, r in LAG.iterrows():
    L.append(f"| {int(r.stage)} | {r.lag / 1e3:.1f}k | {int(r.n)} | {r.excess_chunks_mean:+.1f} | {r.spearman:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}] | "
             f"{r.rel_gain_top_tercile * 100:+.1f} pts | {r.rel_gain_bottom_tercile * 100:+.1f} pts |")
L += ["", "Placebo check: the same correlation with x = the stage-0..2 weight share the sampler would assign from a run's own training "
      "pass rates. For baseline runs no reweighting happened, so any correlation there is regression to the mean (a stage whose pass "
      "rate dips gets more weight and then recovers anyway).", "",
      "| Stage | Lag | floor ρ [95% CI] | baseline placebo ρ [95% CI] |", "|---|---|---|---|"]
for _, r in PLC.iterrows():
    L.append(f"| {int(r.stage)} | {r.lag / 1e3:.1f}k | {r.floor_rho:+.2f} [{r.floor_lo:+.2f}, {r.floor_hi:+.2f}] | "
             f"{r.placebo_baseline_rho:+.2f} [{r.placebo_lo:+.2f}, {r.placebo_hi:+.2f}] |")
(OUT / "adaptive_dynamics_numbers.md").write_text("\n".join(L) + "\n")
print("\n".join(L))

# ------------------------------------------------------------------ figures
def succ_curve(e):
    return e.step.values / 1e3, pd.Series(e.episode_success.values).rolling(3, min_periods=1).mean().values * 100


# fig8: stacked composition per seed
fig, axs = plt.subplots(5, 1, figsize=(13, 17), sharex=True, constrained_layout=True)
for ax, (seed, d) in zip(axs, sorted(TL.items())):
    a = d[d.step >= S.loc[seed, "first_update"]]
    x = a.step.values / 1e3
    Y = a[[f"w{k}" for k in range(K + 1)]].values.T * NS
    ax.stackplot(x, Y, colors=STAGE_COL, alpha=0.85, labels=STAGE_NAME)
    for c in np.cumsum(W_NAT * NS)[:-1]:
        ax.axhline(c, color="black", lw=1.2, ls=(0, (5, 4)))
    ax.set_ylim(0, NS); ax.set_xlim(0, 300); ax.set_ylabel(f"seed {seed}\nchunks per batch (of 128)")
    ax2 = ax.twinx(); sx, sy = succ_curve(FL[seed][0])
    ax2.plot(sx, sy, color="white", lw=4); ax2.plot(sx, sy, color="#00b894", lw=2.2, label="eval success (3-eval MA)")
    ax2.set_ylim(0, 100); ax2.set_ylabel("success (%)", color="#00897b"); ax2.grid(False)
    for nm, v in thresholds(FL[seed][0]).items():
        if np.isfinite(v):
            ax.axvline(v / 1e3, color=TH_COL[nm], lw=1.4, ls=":")
            ax.text(v / 1e3 + 1, 4, nm, color=TH_COL[nm], fontsize=10)
axs[0].set_title("Floor arm: demo-batch composition by stage\n(dashed: baseline's natural split; green: eval success; dotted: success 5/25/50%)")
h1, l1 = axs[0].get_legend_handles_labels()
axs[0].legend(h1[::-1], l1[::-1], loc="upper left", bbox_to_anchor=(0.0, 0.97), fontsize=10, ncol=4,
              facecolor="white", frameon=True, framealpha=0.9)
axs[-1].set_xlabel("environment steps (thousands)")
fig.savefig(FIG / "fig8_floor_composition.png", facecolor="white"); fig.savefig(FIG / "fig8_floor_composition.pdf", facecolor="white")
plt.close(fig)

# fig9: p_k (top) and w_k (bottom) per seed
fig, axs = plt.subplots(2, 5, figsize=(24, 9), sharex=True, constrained_layout=True)
for j, (seed, d) in enumerate(sorted(TL.items())):
    a = d[d.step >= S.loc[seed, "first_update"]]; x = a.step / 1e3
    for k in range(K):
        axs[0, j].plot(x, a[f"p{k}"] * 100, color=STAGE_COL[k], lw=1.8, label=f"p{k}: {STAGE_NAME[k]}→{k + 1}")
        axs[1, j].plot(x, a[f"w{k}"] * 100, color=STAGE_COL[k], lw=1.8, label=f"w{k}")
        axs[1, j].axhline(W_NAT[k] * 100, color=STAGE_COL[k], lw=1, ls=(0, (4, 3)))
    axs[1, j].plot(x, a.w3 * 100, color=STAGE_COL[3], lw=1.8, label="w3 (success)")
    axs[1, j].axhline(W_NAT[3] * 100, color=STAGE_COL[3], lw=1, ls=(0, (4, 3)))
    axs[0, j].set_title(f"seed {seed}"); axs[0, j].set_ylim(-2, 102); axs[1, j].set_ylim(0, 80)
    axs[1, j].set_xlabel("env steps (k)"); axs[1, j].set_xlim(0, 300)
axs[0, 0].set_ylabel("p_k: training pass rate\n(last 64 episodes, %)"); axs[1, 0].set_ylabel("w_k: share of demo batch (%)\ndashed = natural")
axs[0, 0].legend(loc="lower right", fontsize=10); axs[1, 0].legend(loc="center left", fontsize=10, ncol=2)
fig.savefig(FIG / "fig9_floor_p_w.png", facecolor="white"); fig.savefig(FIG / "fig9_floor_p_w.pdf", facecolor="white")
plt.close(fig)

# fig10: TVD vs step with success thresholds
SEED_COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#9b59b6"]
fig, ax = plt.subplots(figsize=(13, 6.4), constrained_layout=True)
ax2 = ax.twinx()
for j, (seed, d) in enumerate(sorted(TL.items())):
    a = d[d.step >= S.loc[seed, "first_update"]]
    ax.plot(a.step / 1e3, a.tvd, color=SEED_COL[j], lw=2.2, label=f"seed {seed}")
    sx, sy = succ_curve(FL[seed][0]); ax2.plot(sx, sy, color=SEED_COL[j], lw=1, alpha=0.45, ls="--")
    th = thresholds(FL[seed][0])
    for nm, mk in (("5%", "o"), ("25%", "s"), ("50%", "D")):
        v = th[nm]
        if np.isfinite(v):
            y = np.interp(v, a.step, a.tvd)
            ax.scatter(v / 1e3, y, marker=mk, s=70, color=SEED_COL[j], edgecolor="black", zorder=5)
for y in (0.1, 0.25, 0.5):
    ax.axhline(y, color="#555555", lw=1, ls=(0, (4, 4))); ax.text(2, y + 0.008, f"TVD {y}", color="#555555", fontsize=11)
ax.set_ylim(0, 0.6); ax.set_xlim(0, 300); ax2.set_ylim(0, 100); ax2.grid(False)
ax.set_xlabel("environment steps (thousands)"); ax.set_ylabel("total variation distance from natural composition")
ax2.set_ylabel("eval success, 3-eval MA (%) — dashed")
ax.set_title("Floor arm: how far the demo batch was from baseline's natural split (solid) and learning curves (dashed)")
from matplotlib.lines import Line2D  # noqa: E402
hs = ax.get_legend_handles_labels()[0] + [Line2D([], [], marker=m, ls="", color="white", markeredgecolor="black", markersize=8)
                                          for m in ("o", "s", "D")]
ax.legend(hs, [f"seed {s}" for s in sorted(TL)] + ["success > 5%", "success ≥ 25%", "success ≥ 50%"], loc="upper left", bbox_to_anchor=(0.0, 0.82), ncol=2, fontsize=11)
fig.savefig(FIG / "fig10_floor_tvd.png", facecolor="white"); fig.savefig(FIG / "fig10_floor_tvd.pdf", facecolor="white")
plt.close(fig)
print("figures written")
