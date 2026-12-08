# Presentation material: three demo-sampling arms on StackCube (RGB)

This is analysis only; there was no new training. The only GPU work was the 200-episode checkpoint tests.

**Arms**, 5 seeds each, 300k environment steps, task `ms-stack-cube-semi`, RGB input:

| Arm | Demo half of each batch | Trained on |
|---|---|---|
| baseline | uniform | seeds 1, 3, 5: RTX 5070 Laptop (shilpitha); seeds 2, 4: RTX 5060 8 GB (vivek) |
| fixed | 25% from each stage | seeds 2, 3, 5: RTX 5070 Laptop; seeds 1, 4: RTX 5060 8 GB |
| floor | adaptive with a success floor (`sampler=adaptive stage_sampler.success_share=floor lam=0 eps=0.05 window=64`) | all 5: RunPod Secure RTX 4090 |

**Colours** are the same in every figure: baseline blue, fixed orange, floor green.

**Statistics:**
- CIs are 95% percentile bootstrap intervals over seeds (10,000 resamples). For differences, each arm's seeds are resampled independently.
- No significance tests are used.
- With 5 seeds per arm, these CIs are rough uncertainty ranges.

Every number below comes from [tables.md](tables.md), which `make_presentation.py` writes.

## Figures

Each figure is in [figures/](figures/) as both PNG and PDF.

| Figure | What it shows | Claim it supports |
|---|---|---|
| `fig1_success_curves` | Eval success (3-eval moving average) vs steps: mean of 5 seeds, 95% CI band, faint individual seeds | Fixed learns later than baseline (AUC −8.9 pts [−15.2, −3.2]), while floor follows baseline (AUC −1.6 pts [−6.1, +3.0]); all three arms end near the same success (74–77%). |
| `fig2_stage_pass_rates` | Pass rate of each stage transition over the last 64 training episodes, one panel per transition | Fixed's delay appears at every transition, not just the last one, and floor overlaps baseline at all three. |
| `fig3_floor_n3_s_on` | Floor arm: n3 (demo success chunks per batch) and s_on (share of online chunk starts at the success stage), 5 seeds overlaid | The floor works as designed: n3 stays at 97 until the agent starts succeeding (about 105–140k steps), then falls to 34–45 as s_on rises to 40–49%. |
| `fig4_test200` | 200-episode test of each 300k checkpoint on the same 200 layouts, all 15 seeds | On the held-out test, floor's 300k checkpoints succeed less often than baseline's (70.4% vs 76.8%, −6.4 pts [−10.7, −2.1]), and fixed is in between (73.4%, −3.4 pts [−6.7, +0.2]). Floor's checkpoints were trained on different hardware (see caveats). |
| `fig5_reward_model_by_stage` | Learned dense reward on the agent's own eval states, stages 0–2 (stage 3 is a constant 2.0) | The reward model's output per stage looks the same in all three arms, so the arms' differences don't come from different reward signals. |
| `fig6_value_on_demos` | Predicted value V(s) on the 25 demo episodes by demo stage, at the 50k–300k checkpoints | As predicted, fixed's value at success states dips and recovers later than the other arms: −0.8 vs baseline at 100k and 150k, shrinking to −0.2 by 300k. Floor tracks baseline. |
| `fig7_stage_success` | Share of episodes reaching each stage: eval episodes over training (3 panels) and the 200-episode test at 300k (bars). Made by `stage_success.py`; full table in [stage_success.md](stage_success.md) | Floor did not raise stage-wise (subtask) success: over training it matches baseline at every stage, and on the 200-episode test it is slightly lower at every stage (stage 2: −4.1 pts [−7.3, −1.0]; stage 3: −6.1 [−10.5, −1.9]). Fixed is behind baseline at every stage during training. |

## Tables

All tables are in [tables.md](tables.md), with CSV versions in [tables/](tables/).

1. **Per-arm metrics:**
   - AUC 0–300k (the pre-registered primary metric), steps to 50%, first eval above 5%, success at 300k from the 32-episode eval, and success from the 200-episode test (all 15 seeds).
   - Files: `arm_metrics.csv`, `per_seed.csv`.
2. **Pairwise differences** with 95% CIs (`pairwise.csv`):

   | | fixed − baseline | floor − baseline | floor − fixed |
   |---|---|---|---|
   | AUC | −8.9 pts [−15.2, −3.2] | −1.6 pts [−6.1, +3.0] | +7.4 pts [+2.4, +13.0] |
   | Steps to 50% | +34k [+15k, +54k] | +3k [−11k, +19k] | −31k [−53k, −10k] |
   | 200-episode test at 300k | −3.4 pts [−6.7, +0.2] | −6.4 pts [−10.7, −2.1] | −3.0 pts [−7.1, +1.0] |

3. **Minimum detectable AUC difference** (`mde_auc.csv`):
   - At 80% power, two-sided α = 0.05, 5 vs 5 seeds: **≈ 9.7 AUC points** using the within-arm SD pooled over all three arms (4.8 pts), or 9.4 points using the baseline arm's SD alone.
   - The floor − baseline gap (1.6 pts) is far below that, so this design could not tell floor and baseline apart.
   - The fixed − baseline gap (8.9 pts) is close to it.
4. **Per-machine breakdown** for baseline and fixed (`per_machine.csv`):
   - On average, the RTX 5060 seeds were a little slower than the RTX 5070 Laptop seeds in both arms: AUC −2.3 pts for baseline and −3.7 pts for fixed, with 2 vs 3 seeds.
   - Fixed was slower than baseline on both machines.
   - On the 200-episode test, the two machines' seeds are close within each arm: baseline 75.3% (laptop) vs 79.0% (Vivek's); fixed 74.2% vs 72.2%.
5. **Time to each stage transition** (`stage_transitions.csv`): the first eval where that stage's pass rate is above 50%. Pass rate = episodes reaching s+1 / episodes reaching s, out of 32, counted only once at least 5 episodes reach s.

   | Transition | baseline | fixed | floor |
   |---|---|---|---|
   | 0→1 grasp | 89k | 109k | 80k |
   | 1→2 cube A on cube B | 114k | 148k | 107k |
   | 2→3 release (success) | 140k | 180k | 141k |

   - Fixed − baseline is +20k, +34k and +41k at the three transitions.
   - Floor − baseline is −9k, −7k and +1k.
6. **Value anchor** (`value_anchor_by_arm.csv`, `value_anchor_success_diffs.csv`): the mean predicted value per demo stage, and the difference between arms at success states at each checkpoint.

## Caveats

- **200-episode test, hardware:** all 5 floor checkpoints were trained on RunPod RTX 4090s, while baseline and fixed were trained on the two local GPUs. So the floor − baseline test difference mixes the sampler with the training hardware. Within baseline and fixed, the two local machines gave similar test results.
- **200-episode test vs 32-episode eval:** floor's 32-episode success at 300k (76.2%) is close to baseline's (77.5%), but on the 200 fixed layouts it is lower (70.4% vs 76.8%). The 32-episode evals use different random layouts at each eval and have about ±7.5 pts of noise each; the 200-episode test is the more precise of the two.
- **Vivek's checkpoints** (baseline seeds 2 and 4, fixed seeds 1 and 4) came from a shared Drive folder. Their configs match the ones on GitHub exactly, and they were loaded as weights only.
- **Same test conditions:** every test ran on the RTX 5070 Laptop, with the same 200 layouts (layout hash checked identical across all runs) and the same planner seed. Results are in `results/test200.csv` and `results/<arm>/seed*/test200/`.
- **Floor hardware vs AUC:** floor's training hardware also differs from the other arms'. Seed-to-seed spread is larger than the per-machine gaps seen in baseline and fixed, but this isn't controlled.
- **Value anchor, data source:** the training logs contain losses and the reward model's dense reward (fig 5), but no Q or value outputs. V(s) was therefore recomputed on the CPU from the checkpoints.
- **Value anchor, sample:** it needs the 50k–250k checkpoints, which exist here only for 11 runs (3 baseline, 3 fixed, 5 floor; Vivek shared only his 300k checkpoints). With 3 seeds, the bootstrap CIs in `value_anchor_success_diffs.csv` are very rough.

## Reproduce (from the repo root)

```bash
# 200-episode tests (GPU, one at a time; per run):
python tools/eval_checkpoint.py <run_dir> --out <run_dir>/test200
python analysis/presentation/collect_test200.py floor:1:runpod=<run_dir> ...   # -> results/test200.csv

# value anchor (CPU):
CUDA_VISIBLE_DEVICES="" python analysis/presentation/value_anchor.py analysis/presentation/value_anchor.csv <run_dir>=floor:1 ...

# figures and tables:
python analysis/presentation/make_presentation.py
python analysis/presentation/stage_success.py   # stage-wise success (fig 7)
```

The floor checkpoints are in the GitHub releases `ckpt-adaptive-seed<N>-runpod`.
