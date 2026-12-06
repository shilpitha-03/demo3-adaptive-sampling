"""CPU tests for sampler=adaptive with stage_sampler.success_share=floor (arm 3, final design).
Usage (from the worktree root):
    CUDA_VISIBLE_DEVICES="" python tests/test_floor.py
"""
import os
import sys
import warnings

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from _common import add_online, make_cfg, seed_all, to_cpu, use_code_root  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
use_code_root(ROOT)
from storage.stage_sampler import (  # noqa: E402
    StageAwareBuffer, floor_n3, pass_rates_from_max_labels, relabel_episode, success_share_of_starts,
)

H1, K, N = 4, 3, 128
RESULTS = []
FLOOR = dict(success_share="floor", lam=0.0, eps=0.05, window=64, prior=0.5, floor_max=97, floor_min=32)


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))


def build(n_online=6, seed=0, **sc):
    seed_all(seed)
    cfg = make_cfg("rgb", "adaptive", stage_sampler={**FLOOR, **sc})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        buf = to_cpu(StageAwareBuffer(cfg))
    if n_online:
        add_online(buf, n_eps=n_online)
    return buf


def want_weights(p, n3, eps=0.05):
    f = (1 - np.asarray(p)) + eps
    return np.concatenate([(1 - n3 / N) * f / f.sum(), [n3 / N]])


# ------------------------------------------------------------------ 1. n3 formula
def test_n3():
    cases = {0.0: 97, 0.1: 84, 0.2: 71, 0.5: 33, 0.51: 32, 0.9: 32, 1.0: 32,
             10.5 / 128: 87,  # 97 - 10.5 = 86.5 -> half up -> 87
             -0.1: 97}
    got = {s: floor_n3(s) for s in cases}
    check("n3 = clip(round(97 - 128 s_on), 32, 97) on 9 cases (incl. clips, half-up)", got == cases, f"{got}")
    brute = all(floor_n3(s) == min(97, max(32, int(np.floor(97 - 128 * s + 0.5))))
                for s in np.linspace(0, 1, 1001))
    check("n3 formula on 1001 s_on in [0,1]", brute)


# ------------------------------------------------------------------ 2. s_on from stored rows
def test_s_on_synthetic():
    nan = float("nan")
    # ep 0: labels reset,0,1,2,3,3 -> stages 0,0,1,2,3,3 -> starts 0..2 (stages 0,0,1): 0 of 3 at K
    # ep 1: reset,3,3,1,3,3,3 -> stages 0,3,3,3,3,3,3 -> starts 0..3: 3 of 4 at K (label-1 after 3 -> 3)
    # ep 2: 3 rows only -> no valid start
    r = [nan, 0, 1, 2, 3, 3, nan, 3, 3, 1, 3, 3, 3, nan, 1, 1]
    e = [0] * 6 + [1] * 7 + [2] * 3
    s, n = success_share_of_starts(r, e, H1, K)
    check("s_on synthetic: 3 of 7 valid starts at stage 3", n == 7 and np.isclose(s, 3 / 7), f"{s}, {n}")
    # same data after a ring-buffer wrap inside ep 1: its last 3 rows sit at the start of storage
    idx = list(range(10, 13)) + list(range(0, 10)) + list(range(13, 16))
    r2, e2 = [r[i] for i in idx], [e[i] for i in idx]
    s2, n2 = success_share_of_starts(r2, e2, H1, K)
    check("s_on unchanged when an episode wraps around the ring buffer", (s2, n2) == (s, n), f"{s2}, {n2}")
    check("s_on of an empty buffer = 0", success_share_of_starts([], [], H1, K) == (0.0, 0))


def test_s_on_buffer():
    buf = build(n_online=0)
    check("no online data yet: s_on = 0", buf.online_success_share() == (0.0, 0))
    add_online(buf, n_eps=6)  # online data = demo episodes 0..5
    s, n = buf.online_success_share()
    ep = buf.row_episode
    want_n = sum(int((ep == e).sum()) - H1 + 1 for e in range(6))
    want_k = sum(int((buf.buckets[K][:, None] == torch.as_tensor(np.nonzero(ep == e)[0])[None]).any(1).sum())
                 for e in range(6))
    check("s_on on the online buffer == demo-bucket success share of the same 6 episodes",
          n == want_n and np.isclose(s, want_k / want_n), f"s_on {s:.4f} ({n} starts), want {want_k}/{want_n}")


# ------------------------------------------------------------------ 3. pass rates
def test_pass_rates():
    m = [0, 1, 1, 2, 3, 3, 0, 2]
    p = pass_rates_from_max_labels(m, K, 0.5)
    # reached 0: 8, reached 1 of them: 6 -> 6/8; reached 1: 6, reached 2: 4 -> 4/6; reached 2: 4 -> 3: 2/4
    check("p_k = P(reach k+1 | reached k), only episodes that reached k", np.allclose(p, [6 / 8, 4 / 6, 2 / 4]), f"{p}")
    p = pass_rates_from_max_labels([0, 0, 1], K, 0.5)
    check("p_k = 0.5 when no episode reached stage k", np.allclose(p, [1 / 3, 0, 0.5]), f"{p}")


# ------------------------------------------------------------------ 4. weights, warmup, histogram, metrics
def test_buffer():
    buf = build()
    nat = buf.natural_weights()
    check("before any pass rates: natural proportions", np.allclose(buf.w_eff, nat), f"{np.round(nat, 4)}")
    check("natural stage-3 share of 128 rounds to floor_max 97", round(N * nat[K]) == 97, f"{N * nat[K]:.2f}")
    buf.set_pass_rates([0.9, 0.2, 0.1], 63)
    check("warmup (63 episodes): natural proportions", np.allclose(buf.w_eff, nat))
    seed_all(5)
    cnt = np.zeros(K + 1)
    for _ in range(400):
        _, st = buf.sample_demo_indices()
        cnt += np.bincount(st.numpy(), minlength=K + 1)
    h = cnt / cnt.sum()
    check("warmup histogram == natural (51,200 draws, < 1 pt)", np.abs(h - nat).max() < 0.01, f"{np.round(h, 4)}")

    s_on, _ = buf.online_success_share()
    for p in ([0.9, 0.2, 0.1], [0.5, 0.5, 0.5], [1.0, 1.0, 0.0], [np.nan, 0.3, 0.7]):
        buf.set_pass_rates(p, 64)
        n3 = floor_n3(s_on)
        pp = np.nan_to_num(np.asarray(p, float), nan=0.5)
        w = buf.w_eff
        check(f"p={p}: weights sum to 1, w3 = n3/128 = {n3}/128, w_k = (1-w3) f_k/sum f (lam=0)",
              np.isclose(w.sum(), 1) and np.isclose(w[K], n3 / N) and np.allclose(w, want_weights(pp, n3)),
              f"{np.round(w, 4)}")

    buf.set_pass_rates([0.9, 0.2, 0.1], 64)
    n3, w = buf._n3, buf.w_eff.copy()
    seed_all(6)
    cnt, exact = np.zeros(K + 1), True
    for _ in range(400):
        _, st = buf.sample_demo_indices()
        c = np.bincount(st.numpy(), minlength=K + 1)
        exact &= c[K] == n3
        cnt += c
    h = cnt / cnt.sum()
    check(f"every batch has exactly n3 = {n3} success chunks (400 batches)", exact)
    check("histogram matches weights (51,200 draws, < 1 pt)", np.abs(h - w).max() < 0.01,
          f"hist {np.round(h, 4)} vs w {np.round(w, 4)}")

    # interior n3 (the demo-replay online data above is ~77% success, so n3 is clipped at 32 there)
    for s_fake, n3_want in ((0.1, 84), (0.0, 97), (0.3, 59)):
        orig = buf.online_success_share
        buf.online_success_share = lambda s=s_fake: (s, 1000)
        buf.set_pass_rates([0.6, 0.3, 0.2], 64)
        buf.online_success_share = orig
        w = buf.w_eff.copy()
        seed_all(8)
        cnt, exact = np.zeros(K + 1), True
        for _ in range(300):
            _, st = buf.sample_demo_indices()
            c = np.bincount(st.numpy(), minlength=K + 1)
            exact &= c[K] == n3_want
            cnt += c
        h = cnt / cnt.sum()
        check(f"s_on={s_fake}: n3 = {n3_want}, every batch exactly {n3_want} success chunks, "
              f"weights sum 1, hist == w (< 1 pt)",
              buf._n3 == n3_want and exact and np.isclose(w.sum(), 1)
              and np.allclose(w, want_weights([0.6, 0.3, 0.2], n3_want)) and np.abs(h - w).max() < 0.01,
              f"n3 {buf._n3}, w {np.round(w, 4)}, hist {np.round(h, 4)}")

    # s_on moves n3: fill the online buffer with more success-rich episodes
    lo = buf._n3
    add_online(buf, n_eps=20)
    buf.set_pass_rates([0.9, 0.2, 0.1], 64)
    s2, _ = buf.online_success_share()
    check("set_pass_rates recomputes s_on and n3 from the current online buffer",
          np.isclose(buf._s_on, s2) and buf._n3 == floor_n3(s2), f"s_on {buf._s_on:.3f}, n3 {lo} -> {buf._n3}")

    # real sample() calls + logged metrics
    seed_all(7)
    buf.sampler_metrics()
    for _ in range(50):
        buf.sample()
    m = buf.sampler_metrics()
    keys = ({"sampler_n_episodes", "sampler_s_on", "sampler_n_on_starts", "sampler_n3"}
            | {f"sampler_{a}{k}" for a in ("w", "hist", "reuse") for k in range(K + 1)}
            | {f"sampler_p{k}" for k in range(K)})
    check("sampler_metrics logs s_on, n3, w_k, p_k, hist (+ reuse, n_episodes)", set(m) == keys,
          f"{sorted(set(m) ^ keys)}")
    check("logged hist3 == n3/128 exactly over 50 sample() calls", np.isclose(m["sampler_hist3"], buf._n3 / N),
          f"{m['sampler_hist3']:.4f} vs {buf._n3 / N:.4f}")
    check("logged n3 / s_on / w match the buffer state",
          m["sampler_n3"] == buf._n3 and m["sampler_s_on"] == buf._s_on and
          all(np.isclose(m[f"sampler_w{k}"], buf.w_eff[k]) for k in range(K + 1)))


# ------------------------------------------------------------------ 5. the Hydra overrides used by cloud/run_seed.sh
def test_hydra_overrides():
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    with initialize_config_dir(config_dir=os.path.join(ROOT, "demo3", "config"), version_base=None):
        cfg = compose("demo3", overrides=[
            "sampler=adaptive", "stage_sampler.success_share=floor", "stage_sampler.lam=0",
            "stage_sampler.eps=0.05", "stage_sampler.window=64"])
    sc = cfg.stage_sampler
    check("Hydra: success_share=floor lam=0 eps=0.05 window=64 floor 97/32 compose",
          sc.success_share == "floor" and float(sc.lam) == 0 and sc.eps == 0.05 and sc.window == 64
          and sc.floor_max == 97 and sc.floor_min == 32, OmegaConf.to_yaml(sc).replace("\n", "; "))
    seed_all(0)
    c2 = make_cfg("rgb", "adaptive", stage_sampler=OmegaConf.to_container(sc))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = StageAwareBuffer(c2)
    check("composed config -> floor mode, lam 0", b.floor and b.lam == 0.0)


if __name__ == "__main__":
    test_n3()
    test_s_on_synthetic()
    test_pass_rates()
    test_hydra_overrides()
    test_s_on_buffer()
    test_buffer()
    n_ok = sum(ok for _, ok in RESULTS)
    print(f"\n{n_ok}/{len(RESULTS)} checks passed")
    sys.exit(0 if n_ok == len(RESULTS) else 1)
