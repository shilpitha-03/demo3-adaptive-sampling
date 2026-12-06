# Sampler arms: uniform vs fixed stage weights vs adaptive stage weights

Task `ms-stack-cube-semi` (RGB), 300k env steps per run, 5 seeds per arm. Every run uses the baseline command (see `docs/RUN_BASELINE_SEEDS.md` §8). The only extra override is `sampler=...`.

| Arm | Override | What changes | Code | Seeds |
|---|---|---|---|---|
| 1. uniform (baseline) | `sampler=uniform` (default) | nothing: the original `EnsembleBuffer` | `505b8d3` | 1–5, done (`results/baseline/`) |
| 2. fixed | `sampler=fixed` | demo half drawn 25% from each sampling stage 0–3 | `exp/stage-sampler` | 1–5 |
| 3. adaptive | `sampler=adaptive` | stage weights follow live training pass rates | `exp/stage-sampler` | 1–5 |

Arm 2 separates "rebalance the demo half by stage" from "rebalance it adaptively". Uniform sampling draws about 4/3/16/76% of demo chunks from stages 0/1/2/3, so fixed weights are already a large change: 32 slices per stage instead of about 6/4/21/97.

Only the demo half of each batch (128 of 256 slices) is reweighted. The online half, BC pretraining and discriminator training are unchanged. With `sampler=uniform`, the new code is never built. `tests/output/bitwise_uniform.txt` shows that with a fixed seed, its first 100 batches are bit-for-bit identical to `505b8d3`.

## Sampler definition (fixed before any arm-2/3 run)

- **Sampling stage of a demo row:**
  - Normally, its stage label.
  - Each demo's first (reset) row is stage 0.
  - A label-1 row that follows an earlier label-2/3 row in the same episode takes that higher label. This memory resets at any label-0 row.
- **Chunk stage:** the sampling stage of the chunk's first row. Only chunks whose H+1 = 4 rows are all in one episode are used.
- **Per update:** 128 stage ids are drawn from Multinomial(w), then a start uniformly within each stage.
- **Weights:**
  - `fixed`: w = [0.25, 0.25, 0.25, 0.25].
  - `adaptive`:
    - w3 = 0.25.
    - For k = 0, 1, 2: f_k = (1 − p_k) + 0.05, q_k = 0.3/3 + 0.7·f_k/Σf, w_k = 0.75·q_k.
    - p_k = P(reach stage k+1 | reached stage k) over the last 64 training episodes (0.5 if undefined).
    - The weights stay fixed until 64 episodes exist, then are updated after every batch of 16 training episodes.
- **Config:** `stage_sampler: {success_share: 0.25, lam: 0.3, eps: 0.05, window: 64, prior: 0.5}`.
- **Logged in `train.csv` every 1,600 env steps** (one row per batch of 16 episodes):
  - `sampler_w{k}`: the weights in use
  - `sampler_p{k}`: the pass rates
  - `sampler_hist{k}`: the sampled-stage share since the previous row
  - `sampler_reuse{k}`: cumulative draws per chunk start

## Pre-registered metrics

These are fixed now, before any arm-2/3 results exist. Every metric uses the budget of 0–300k env steps.

1. **Steps to 50%:** the first eval step at which the trailing 3-eval moving average of `episode_success` is ≥ 50%. (Evals are every ~5k steps with 32 episodes each.)
2. **AUC 0–300k:** mean eval success over 0–300k (trapezoid on a 5k grid, linear interpolation between evals).
3. **Test success of the 300k checkpoint:** 200 test episodes of every run's `models/agent_300000.pt`, baseline runs included, with `tools/eval_checkpoint.py` (added in commit `1cce646`; every run is tested with the script at one commit).
   - **Layouts:** 10 seeded resets (seeds 900000–900009) × 20 parallel envs. That's the same 200 initial layouts for every run: layout fingerprint `layout_sha256 = 8f8ef52811cde049e5c7b67a26cbf06d50651ba9d79651ef5423cc3624c18d4f`. A run whose output shows a different hash is not comparable.
   - **Policy:** the planner is seeded with 0 for every run. The agent and env are rebuilt from the run's own `config.yaml`, with only `num_envs` changed to 20.
   - **Metric:** success flag at the last step (as in `eval.csv`). The JSON summary also gives a Wilson 95% interval per run and the reach rates for stages 1–3.
   - **Cost:** about 4.6 min per run on the RTX 5070 Laptop (one GPU job at a time).

**Reporting:**
- Per arm: mean and a 95% bootstrap CI over seeds (percentile, 10,000 resamples of the 5 seeds).
- The arm-minus-baseline difference, with its bootstrap CI.
- Every per-seed value in a table.
- **No significance claims, p-values or "X beats Y" statements.** With 5 seeds, the baseline spread gives minimum detectable differences of about 9 points of AUC and about 25k steps to 50%. Smaller differences are reported as not resolved.

Secondary (descriptive only): the mean of the last 5 evals, success at 300k from the regular eval, per-stage reach rates, and the logged sampler weights.

## Baseline spread (arm 1)

`baseline_spread.txt`, produced by `python tools/baseline_spread.py`. The table uses the pre-registered 3-eval moving average.

| Seed | Machine | Steps to 50% (3-eval MA) | Success at 300k (32 eps) | AUC 0–300k |
|---|---|---|---|---|
| 1 | RTX 5070 Laptop (shilpitha) | 186k | 62.5%* | 29.0% |
| 2 | RTX 5060 Laptop 8 GB (vivek) | 176k | 78.1% | 33.8% |
| 3 | RTX 5070 Laptop (shilpitha) | 155k | 87.5% | 40.9% |
| 4 | RTX 5060 Laptop 8 GB (vivek) | 176k | 81.2% | 34.0% |
| 5 | RTX 5070 Laptop (shilpitha) | 166k | 78.1% | 38.8% |
| **mean** | | **172k** | **77.5%** | **35.3%** |
| min – max | | 155k – 186k | 62.5% – 87.5% | 29.0% – 40.9% |

\* Seed 1 ran to 500k with the older eval cadence, so its last eval at or before 300k is at 296k.

## Preview of the adaptive weights (no training)

`preview/` holds the output of `python tools/preview_adaptive_weights.py`. It replays each baseline seed's logged training pass rates through the adaptive weight function. This is only indicative: under adaptive sampling the pass rates themselves would change.

Averaged over 0–250k and the 5 seeds, the default config moves about 14 of the 128 demo slices per batch away from fixed [32, 32, 32, 32]: about −8 from stage 0, −2 from stage 1 and +10 to stage 2. The time-averaged weights over 0–300k are about [0.19, 0.23, 0.33, 0.25]. Before ~80k steps, while grasping is still being learned, stages 0 and 1 are upweighted. After that, stage 2 (stacking) dominates, at up to ~0.5.

## Layout

```
experiments/arms/
  README.md               this file
  baseline_spread.{txt,csv}
  preview/                adaptive_weights_preview.png, preview_metrics.csv, summary.txt
results/fixed/seed<N>_<machine>/      arm 2 runs (same files as results/baseline/*)
results/adaptive/seed<N>_<machine>/   arm 3 runs
```
