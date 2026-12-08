# What the adaptive "floor" sampler did during training

This is analysis only: nothing was retrained and the sampler code was not changed. The analysis covers the 5 floor seeds (`sampler=adaptive stage_sampler.success_share=floor lam=0 eps=0.05 window=64`), 0–300k environment steps. `adaptive_dynamics.py` generates every number here. The full tables are in [adaptive_dynamics_numbers.md](adaptive_dynamics_numbers.md) and `tables/adaptive_*.csv`.

Stages: 0 = reach/approach, 1 = cube A grasped, 2 = A on B, 3 = success.

## 1. What the code does

All paths are relative to `demo3/`.

**Where the sampler applies.** It changes only the **demo half of the online-update batches**.
- `TDMPC2.update` calls `buffer.sample()` ([tdmpc2.py:500](../../demo3/tdmpc2.py#L500)), which goes to `StageAwareBuffer.sample` ([storage/stage_sampler.py:239-255](../../demo3/storage/stage_sampler.py#L239-L255)).
- That function builds the demo half from `sample_demo_indices`. The online half comes from the unchanged `Buffer.sample` (line 249).

**Where it does not apply:**
- **BC pretraining** uses `self.buffer._offline_buffer` directly ([trainer/demo3_trainer.py:220, 234](../../demo3/trainer/demo3_trainer.py#L220); `init_bc` at [tdmpc2.py:126](../../demo3/tdmpc2.py#L126)). It samples uniformly over demos, so it is unaffected.
- **Discriminator training** uses `buffer.sample_for_disc` ([common/discriminator.py:61](../../demo3/common/discriminator.py#L61)), which calls `_offline_buffer.sample_single` ([storage/ensemble_buffer.py:65-67](../../demo3/storage/ensemble_buffer.py#L65-L67)). It is unaffected too.

**Pass rates p_k:**
- After each batch of training episodes, the trainer takes the max stage label of the last `window` = 64 training episodes ([demo3_trainer.py:174, 326-338](../../demo3/trainer/demo3_trainer.py#L326-L338)).
- It turns them into p_k = P(reach k+1 | reach k) with `pass_rates_from_max_labels` ([stage_sampler.py:57-64](../../demo3/storage/stage_sampler.py#L57-L64)).
- If no episode reached stage k, p_k is the prior 0.5.
- Eval episodes are not used.
- This runs every 1,600 environment steps (one batch of 16 parallel episodes of 100 steps).

**Warmup:**
- Until 64 episodes have been seen (`n_ep >= window`, [stage_sampler.py:197](../../demo3/storage/stage_sampler.py#L197)), all 128 demo chunks are drawn in natural proportions (lines 203-205). 64 episodes are reached at **step 6.4k**.
- Updates only start at `seed_steps` = 16,000 ([envs/\_\_init\_\_.py:56](../../demo3/envs/__init__.py#L56); [demo3_trainer.py:368-381](../../demo3/trainer/demo3_trainer.py#L368-L381)).
- So **no update batch was ever drawn with warmup weights**. The first update already used adaptive weights.

**s_on:**
- s_on is the share of valid online chunk starts (H+1 = 4 consecutive rows inside one episode) whose first row is at stage 3.
- It is computed over the **whole online buffer** at every `set_pass_rates` call ([stage_sampler.py:82-108, 211-220](../../demo3/storage/stage_sampler.py#L211-L220)).

**n3, the demo success chunks per batch:**
- n3 = clip(round_half_up(97 − 128·s_on), 32, 97) ([stage_sampler.py:76-79](../../demo3/storage/stage_sampler.py#L76-L79)).
- Exactly n3 chunks of stage 3 are put into every batch (lines 224-226).
- So stage 3 gets 97/128 = 75.8% while the agent never succeeds. That share falls by one chunk per 0.78 percentage points of online success share, down to the minimum of 32 (25%).

**Weights w for stages 0–2:**
- f_k = (1 − p_k)^1 + eps with eps = 0.05. Because lam = 0, the mixing with uniform is off ([stage_sampler.py:67-73](../../demo3/storage/stage_sampler.py#L67-L73)).
- q_k = f_k / Σ f, and w_k = q_k · (1 − n3/128), with w_3 = n3/128 (lines 199-202).
- The remaining 128 − n3 chunks are drawn by `torch.multinomial(q, 128 − n3, replacement=True)` (line 225), so the stage 0–2 counts vary from batch to batch around 128·w_k.

**Within a stage:**
- The chunk start is drawn **uniformly with replacement** from that stage's pool of valid starts (`torch.randint`, line 235).
- A chunk's stage is the relabelled stage of its first row (lines 42-54, 157-174).
- Pools over the 25 demos: 109 / 80 / 397 / 1,864 starts for stages 0 / 1 / 2 / 3 (2,450 in total).

**Volume:**
- There are 400 updates per 1,600-step interval (16 envs / `steps_per_update` 4), plus a one-off burst of 4,000 updates at 16k.
- In total: 74,796 updates = **9,573,888 demo chunks per seed**.

**Natural (baseline-uniform) composition** of the 128 demo chunks: 5.7 / 4.2 / 20.7 / 97.4.

## 2. Timelines: what was logged and what was recomputed

There is one row per 1,600-step interval in `tables/adaptive_timeline_seed{1..5}.csv`.

| Quantity | Source |
|---|---|
| p_0..p_2, s_on, n3, w_0..w_3, episodes seen | **logged** in `train.csv` (`sampler_p*`, `sampler_s_on`, `sampler_n3`, `sampler_w*`, `sampler_n_episodes`) |
| chunks actually drawn per stage | **logged**: `sampler_hist*` (the per-interval histogram, drawn under the previous row's weights) and `sampler_reuse*` (cumulative draws / pool size). Per-interval counts = Δreuse_k × pool_k |
| n3 and w from p_k and s_on | **recomputed** with the training code's own `floor_n3` and `adaptive_weights`, as a check: logged n3 matches exactly (max diff 0) and w matches to 3.6e-16 |
| TVD from natural, chunks moved, replay per chunk, max/min weight ratio, top stage, phase | **recomputed** from the logged columns |
| training reach and pass rates | **logged** (`train_reach_stage*`, `train_pass_stage*`) |
| eval pass rates and bottleneck | **recomputed** from the logged `eval.csv` stage-success columns (32 episodes per eval) |

Phases (per seed) are defined from the eval success curve:
- "before 5%": up to the first eval with success above 5%.
- "5% → 50%": from there until the 3-eval moving average reaches 50%.
- "after 50%": the rest.

| Seed | first eval > 5% | MA ≥ 25% | MA ≥ 50% |
|---|---|---|---|
| 1 | 120.0k | 166.4k | 200.0k |
| 2 | 105.6k | 145.6k | 171.2k |
| 3 | 100.8k | 131.2k | 166.4k |
| 4 | 120.0k | 166.4k | 176.0k |
| 5 | 120.0k | 150.4k | 160.0k |

Figures:
- **fig8_floor_composition**: chunks per batch by stage over training, against the natural split.
- **fig9_floor_p_w**: logged p_k and w_k.
- **fig10_floor_tvd**: TVD from natural, with the phase markers.

## 3. Answers, per floor seed

### a. When did it leave warmup, and when did it first differ from the natural split?

Warmup ended at **6.4k** for every seed, which is before any update. At the first update (16k), the batch was already different from natural: **TVD 0.113 / 0.098 / 0.077 / 0.112 / 0.109** for seeds 1–5. So TVD > 0.05 held from the very first update in all seeds.

This early difference was **not** a success floor. n3 stayed at 97, which is almost the natural 97.4. It first dropped below 97 at 142.4k / 105.6k / 105.6k / 134.4k / 124.8k. (Seed 2 also briefly had n3 = 96 from 11.2k to 19.2k, from a few early successes in the buffer, then went back to 97.)

The difference was a reshuffle among stages 0–2:
- Before 5% success, stage 2 had not been reached in many windows, so p_2 sat at the **0.5 prior**. That was 57 / 55 / 43 / 29 / 28% of the pre-5% intervals.
- With p_0 and p_1 near 0 (f ≈ 1.05) and p_2 = 0.5 (f = 0.55), stage 2 was **under-weighted**.
- Mean chunks per batch before 5%, for stages 0 / 1 / 2: 9.8 / 12.0 / 9.2 (seed 1) up to 7.5 / 11.1 / 12.4 (seed 5). Natural is 5.7 / 4.2 / 20.7.
- So during the pre-learning phase the sampler gave about half the natural number of A-on-B chunks and 2–3× the grasp chunks.

### b. How large did the shift get, and when?

TVD stayed between about 0.02 and 0.11 until ~150k.
- It rose above 0.10 again around the time success passed 50%.
- It passed 0.25 at **251.2k / 230.4k / 214.4k / 240.0k / 230.4k**.
- It never reached 0.5. The maximum was 0.409 / 0.448 / 0.495 / 0.448 / 0.495, always at 297.6–299.2k, the end of training.

The big shift is the success floor: n3 falls from 97 toward 34–45 as online success fills the buffer (fig3, fig10).

### c. How many demo chunks were moved, and when?

Moved = ½ Σ_k |drawn_k − natural share_k × drawn|, from the logged histograms.

| Seed | before 5% | 5% → 50% | after 50% | total | after-50% share of all moved |
|---|---|---|---|---|---|
| 1 | 0.37M (9.7%) | 0.13M (5.2%) | 0.79M (24.9%) | 1.30M (13.5%) | 61% |
| 2 | 0.32M (9.4%) | 0.10M (4.7%) | 1.09M (26.5%) | 1.50M (15.7%) | 72% |
| 3 | 0.25M (7.7%) | 0.12M (5.7%) | 1.30M (30.7%) | 1.67M (17.5%) | 78% |
| 4 | 0.33M (8.5%) | 0.07M (4.0%) | 0.97M (24.7%) | 1.37M (14.3%) | 71% |
| 5 | 0.31M (8.0%) | 0.06M (4.4%) | 1.15M (25.9%) | 1.52M (15.8%) | 76% |

Percentages in brackets are shares of all demo chunks drawn in that phase.

- After 50%, almost every moved chunk is a success chunk removed by the floor (0.79–1.30M per seed).
- Before 50% success, only **6.9–7.9%** of demo chunks were moved, and they were moved between stages 0–2. Success chunks removed before 50% were only 0.04–0.10M per seed.

### d. Did the top-weighted stage track the real bottleneck?

The bottleneck is the stage with the lowest eval pass rate (a stage is counted only if ≥ 5 of 32 episodes reached it).

**Stability.** The ranking was stable: **5 / 8 / 6 / 7 / 13** changes of the top stage (among 0–2) out of 178 intervals.

**Which stage was on top:**
- Among stages 0–2, stage 2 was top 79 / 80 / 87 / 89 / 87% of the time, and stage 1 for the rest. Stage 0 was top ≤ 2% of the time.
- Including stage 3, the success stage held the largest weight 99 / 89 / 83 / 100 / 90% of the time.

**Match with the eval bottleneck:**

| Seed | overall | before 5% | 5% → 50% | after 50% |
|---|---|---|---|---|
| 1 | 71% | 27% | 100% | 95% |
| 2 | 76% | 26% | 100% | 100% |
| 3 | 79% | 50% | 100% | 89% |
| 4 | 60% | 18% | 91% | 84% |
| 5 | 74% | 41% | 100% | 93% |

- Match with the training-episode bottleneck is 100%. That holds by construction, because the weights come from the training pass rates.
- The poor match before 5% is the 0.5 prior from (a): while stage 2 was unreached in training, the sampler pointed at stage 0 or 1.

### e. Were the weights flat?

Max/min weight ratio among stages 0–2, as median [10th, 90th percentile]:
- 3.49 [1.81, 5.96]
- 2.95 [1.71, 6.92]
- 3.73 [1.91, 6.65]
- 2.31 [1.41, 4.57]
- 3.35 [1.59, 7.44]

Over all four stages the median ratio is 11.4–14.4, set by the stage-3 floor. fig9 shows that the weights move smoothly, with no visible per-interval noise.

### f. Did upweighting just repeat a small pool?

Pools: **109 / 80 / 397 / 1,864**. Under baseline (uniform), every chunk is replayed 522 times per 10k updates.

Floor, mean replays per chunk per 10k updates:

| Stage | Replays | vs baseline |
|---|---|---|
| 0 | 791–967 | 1.5–1.9× |
| 1 | 1,495–1,598 | ≈ 3× |
| 2 | 561–715 | 1.1–1.4× |
| 3 | 415–454 | 0.8–0.9× |

The top-weighted stage (0–2) averaged 713–907 replays (1.4–1.7× baseline). Its peak over single intervals was 1,741–1,852 (3.3–3.5×) in four seeds and 4,084 (7.8×) in seed 5.

Stage 2, the stage most often on top, has the largest non-success pool (397 starts, 16% of all starts).

### g. Did the extra weight on a stage come before that stage improved?

**Method:**
- x = floor's extra chunks of stage k per batch versus natural.
- y = floor's later gain in training pass rate of stage k over the next 9.6k, 19.2k or 28.8k steps, minus the baseline seeds' mean gain over the same window.

**Floor correlations.** Spearman ρ pooled over seeds ranges from **+0.11 to +0.39**. Stage 1 is the strongest (+0.29 to +0.39) and stage 2 the weakest (+0.11 to +0.14).

**Placebo.** The same correlation can be computed for the baseline runs, with x = the weight the sampler *would* have given from that run's own training pass rates (nothing was reweighted there). It comes out at **+0.21 to +0.38**, overlapping floor at every stage and lag. For example, stage 2 at 19.2k: floor +0.28 [+0.12, +0.47], baseline placebo +0.38 [+0.25, +0.53].

So the positive correlation is regression to the mean: a stage whose pass rate dips gets weight and then recovers anyway. **There is no detectable extra improvement that follows the weighting.** The windows overlap and there are 5 seeds, so this can't rule out a small effect.

## 4. Verdicts on the three explanations

**(i) "The adaptive part only acted after learning was mostly done." Supported, for most of the reallocation.**
- 61–78% of all moved demo chunks were moved after eval success passed 50%, mostly success chunks removed by the floor.
- TVD passed 0.25 only at 214–251k.
- n3 left 97 only at 105–142k, right around first success.
- Before 50%, the sampler moved only 6.9–7.9% of demo chunks, as a reshuffle among stages 0–2. That reshuffle was sizeable in relative terms (2–3× grasp chunks), but it was not "nothing".
- Before 5%, the reshuffle actually put *fewer* A-on-B chunks in each batch than uniform (≈ 9–12 vs 20.7) because of the 0.5 prior on the unreached stage.

**(ii) "Upweighting just repeated a small chunk pool." Not supported as the main explanation.**
- The stage most often upweighted was stage 2, the largest non-success pool (397 starts), replayed on average only 1.1–1.4× as often as under baseline.
- The top stage averaged 1.4–1.7× baseline replay.
- The one true small-pool case is stage 1 (80 starts, ≈ 3× replay, peaks of 3.3–7.8×). That is a real concentration, but it was rarely the top stage (11–21% of the time).

**(iii) "The weights were too flat or noisy to target the real bottleneck." Not supported for flatness or noise; the targeting itself was mixed.**
- The weights were neither flat nor noisy: the median max/min ratio among stages 0–2 was 2.3–3.7, and the top stage changed only 5–13 times in 178 intervals.
- They also matched the eval bottleneck 91–100% of the time between 5% and 50% success.
- But they pointed at the wrong stage before 5% (18–50% match, from the 0.5 prior).
- And the lagged analysis (g) shows no improvement beyond what the baseline placebo also shows.
- So the sampler did target the bottleneck during the learning phase, but we see no evidence that this targeting sped up learning.

**Overall.** During the phase where learning happened (≈ 100–200k), the floor arm's demo batches were within about 5–8% of the uniform baseline's. That fits the earlier results, where floor's AUC and per-stage success track baseline (fig1, fig7). The large changes in demo composition came after 50% success. They removed success chunks from the batch, and they are a plausible but untested contributor to floor's lower 200-episode test score (70.4% vs 76.8%). That comparison also mixes in a hardware difference (RunPod vs local), so it can't be attributed to the sampler.
