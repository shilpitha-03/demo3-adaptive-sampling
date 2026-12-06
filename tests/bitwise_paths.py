"""Bit-for-bit check of the sampler=uniform AND sampler=fixed paths against another code root.

    CUDA_VISIBLE_DEVICES="" python tests/bitwise_paths.py dump  <code_root> <uniform|fixed> <out.pt>
    CUDA_VISIBLE_DEVICES="" python tests/bitwise_paths.py compare <a.pt> <b.pt>

`dump` builds the buffer that <code_root>'s train.py builds for the given sampler with a fixed seed,
adds the same online data, then calls sample() 100 times. For sampler=fixed it also calls
set_pass_rates() + sampler_metrics() every 10 samples, as the trainer does every 1,600 env steps,
with pass rates and episode counts that cross the 64-episode warmup. It saves a SHA-256 of every
returned tensor, every logged sampler metric, the online SliceSampler's index sets and the torch RNG
state at the end. Run it in a separate process per code root so the imports cannot mix.
Used to show that adding success_share=floor left the uniform and fixed paths unchanged.
"""
import hashlib
import os
import sys
import warnings

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from _common import add_online, make_cfg, seed_all, to_cpu, use_code_root  # noqa: E402

N = 100
SCHEDULE = [(np.array([0.9, 0.2, 0.1]), 16), (np.array([0.7, 0.4, 0.3]), 48),
            (np.array([0.8, 0.5, 0.2]), 64), (np.array([0.95, 0.9, 0.6]), 64),
            (np.array([np.nan, 0.5, 0.5]), 64)]


def sha(x):
    if hasattr(x, "items"):  # TensorDict obs
        return hashlib.sha256(b"".join(sha(v).encode() for _, v in sorted(x.items(True, True)))).hexdigest()
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def dump(root, sampler, out):
    use_code_root(root)
    import storage.ensemble_buffer as eb
    from storage.stage_sampler import StageAwareBuffer

    cfg = make_cfg("rgb", sampler)
    buffer_cls = eb.EnsembleBuffer if sampler == "uniform" else StageAwareBuffer  # = train.py
    seed_all(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        buf = to_cpu(buffer_cls(cfg))
    add_online(buf, n_eps=6)
    assert type(buf) is buffer_cls
    online_idx = []
    s = buf._buffer._sampler
    f0 = s.sample

    def rec(storage, bs):
        r = f0(storage, bs)
        online_idx.append((r[0][0] if isinstance(r[0], tuple) else r[0]).clone())
        return r
    s.sample = rec
    torch.manual_seed(1234)
    hashes, metrics = [], []
    for i in range(N):
        if sampler != "uniform" and i % 10 == 0:
            p, n = SCHEDULE[(i // 10) % len(SCHEDULE)]
            buf.set_pass_rates(p, n)
        obs, act, rew, task = buf.sample()
        hashes.append((sha(obs), sha(act), sha(rew), task is None))
        if sampler != "uniform" and i % 10 == 9:
            metrics.append(buf.sampler_metrics())
    torch.save(dict(root=root, sampler=sampler, online_idx=online_idx, hashes=hashes,
                    metrics=metrics, rng_after=torch.get_rng_state()), out)
    print(f"{root} [{sampler}]: {N} batches, {len(metrics)} metric rows saved to {out}")


def compare(a, b):
    A, B = torch.load(a, weights_only=False), torch.load(b, weights_only=False)
    print(f"A = {A['root']} [{A['sampler']}]")
    print(f"B = {B['root']} [{B['sampler']}]")
    ok = A["sampler"] == B["sampler"]
    same = [torch.equal(x, y) for x, y in zip(A["online_idx"], B["online_idx"])]
    good = len(same) == N and len(B["online_idx"]) == N and all(same)
    ok &= good
    print(f"[{'PASS' if good else 'FAIL'}] online half: {sum(same)}/{N} index sets identical")
    hs = [x == y for x, y in zip(A["hashes"], B["hashes"])]
    good = len(hs) == N and all(hs)
    ok &= good
    print(f"[{'PASS' if good else 'FAIL'}] returned obs/action/reward tensors: {sum(hs)}/{N} SHA-256 identical")
    good = A["metrics"] == B["metrics"]
    ok &= good
    print(f"[{'PASS' if good else 'FAIL'}] logged sampler metrics identical ({len(A['metrics'])} rows, "
          f"keys {sorted(A['metrics'][0]) if A['metrics'] else []})")
    r = torch.equal(A["rng_after"], B["rng_after"])
    ok &= r
    print(f"[{'PASS' if r else 'FAIL'}] torch RNG state after {N} samples identical")
    print("BIT-FOR-BIT IDENTICAL" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if sys.argv[1] == "dump":
        dump(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        compare(sys.argv[2], sys.argv[3])
