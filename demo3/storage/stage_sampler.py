"""
Stage-aware sampling of the DEMO half of each batch (sampler=fixed | adaptive).

Only the demo half (128 slices of H+1 rows) is reweighted by sampling stage; the online
half is drawn by the unchanged Buffer.sample(). sampler=uniform never constructs this
class: train.py keeps the original, unmodified EnsembleBuffer.

Sampling stage of a demo row (labels are the semi-sparse stage label 0..n_stages):
  - each demo's first (reset) row is stage 0;
  - a label-1 row that follows an earlier label-2/3 row in the same episode takes that
    most recent higher label ("on B, just released" / success flicker), and this memory
    is reset by any label-0 row (re-grasp);
  - otherwise the stage is the label.
Chunk stage = sampling stage of the chunk's first row.

Weights over stages {0..K} (K = n_stages):
  fixed:    w_k = 1/(K+1)
  adaptive: w_K = success_share; for k < K: f_k = (1 - p_k) + eps,
            q_k = lam/K + (1 - lam) f_k / sum(f),  w_k = (1 - success_share) q_k
  p_k = P(reach k+1 | reached k) over the last `window` training episodes (prior if
  undefined). Fixed weights are used until `window` episodes exist.
  adaptive with success_share=floor (arm 3, final design):
            s_on = fraction of valid ONLINE chunk starts whose sampling stage is K,
                   recomputed at every set_pass_rates() call (every ~1,600 env steps);
            n3 = clip(round(floor_max - n_slices * s_on), floor_min, floor_max) demo chunks of
                 stage K per batch, drawn exactly (128 slices: floor_max 97, floor_min 32);
            the other n_slices - n3 go to stages 0..K-1 by Multinomial over
            q_k = lam/K + (1 - lam) f_k / sum(f), f_k = (1 - p_k) + eps (lam = 0 for arm 3).
            Logged w_K = n3 / n_slices, w_k = (1 - w_K) q_k.
            Until `window` episodes exist: natural proportions (what uniform sampling gives).
"""
import warnings

import numpy as np
import torch

from storage.buffer import Buffer
from storage.ensemble_buffer import EnsembleBuffer


# ---------------------------------------------------------------- pure functions
def relabel_episode(labels):
    """Sampling stage of every row of one demo episode (row 0 = reset row)."""
    out, mem = [], None
    for t, lab in enumerate(labels):
        lab = int(lab)
        if t == 0 or lab <= 0:  # reset row (NaN label cast to INT_MIN) or label 0
            s, mem = 0, None
        elif lab == 1:
            s = mem if mem is not None else 1
        else:
            s, mem = lab, lab
        out.append(s)
    return out


def pass_rates_from_max_labels(max_labels, n_stages, prior=0.5):
    """p_k = P(max label >= k+1 | max label >= k), k = 0..n_stages-1."""
    m = np.asarray(list(max_labels), dtype=float)
    p = []
    for k in range(n_stages):
        reached = m >= k
        p.append(float((m[reached] >= k + 1).mean()) if reached.any() else float(prior))
    return np.array(p)


def adaptive_weights(p, success_share=0.25, lam=0.3, eps=0.05):
    """Weights over stages 0..K from pass rates p_0..p_{K-1}."""
    p = np.nan_to_num(np.asarray(p, dtype=float), nan=0.5)
    K = len(p)
    f = (1.0 - p) + eps
    q = lam / K + (1.0 - lam) * f / f.sum()
    return np.concatenate([(1.0 - success_share) * q, [success_share]])


def floor_n3(s_on, n_slices=128, floor_max=97, floor_min=32):
    """Demo success chunks per batch: clip(round(floor_max - n_slices * s_on), floor_min, floor_max).
    round = half up."""
    return int(np.clip(np.floor(floor_max - n_slices * float(s_on) + 0.5), floor_min, floor_max))


def success_share_of_starts(reward, episode, H1, K):
    """Fraction of valid chunk starts whose sampling stage is K, for a buffer's stored rows.

    reward: stage labels (NaN on reset rows), episode: episode id, both in storage order.
    Rows of one episode are put back in time order if the ring buffer wrapped inside it.
    A chunk start is valid if H1 rows of the same episode follow it (including itself).
    Returns (share, number of valid starts)."""
    reward = np.asarray(reward, dtype=float)
    episode = np.asarray(episode)
    if len(reward) == 0:
        return 0.0, 0
    lab = np.where(np.isnan(reward), -1, reward).astype(np.int64)
    order = np.argsort(episode, kind="stable")
    ep_sorted = episode[order]
    cuts = np.flatnonzero(np.diff(ep_sorted)) + 1
    n_valid = n_succ = 0
    for rows in np.split(order, cuts):
        gap = np.flatnonzero(np.diff(rows) != 1)
        if len(gap):  # wrapped: the block at the end of storage is earlier in time
            rows = np.concatenate([rows[gap[0] + 1:], rows[:gap[0] + 1]])
        m = len(rows) - H1 + 1
        if m <= 0:
            continue
        st = np.asarray(relabel_episode(lab[rows]))[:m]
        n_valid += m
        n_succ += int((np.minimum(st, K) == K).sum())
    return (n_succ / n_valid if n_valid else 0.0), n_valid


def redistribute_empty(w, sizes):
    """Give the weight of empty stages to the non-empty ones, proportionally."""
    w = np.asarray(w, dtype=float)
    nonempty = np.asarray(sizes) > 0
    if not nonempty.any():
        raise RuntimeError("No valid demo chunk starts in any stage")
    w = w * nonempty
    return w / w.sum()


# ---------------------------------------------------------------- buffer
class StageAwareBuffer(EnsembleBuffer):
    """EnsembleBuffer whose demo half is drawn per sampling stage."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.mode = cfg.sampler
        assert self.mode in ("fixed", "adaptive"), f"unknown sampler {self.mode}"
        sc = cfg.stage_sampler
        ss = getattr(sc, "success_share", 0.25)
        self.floor = self.mode == "adaptive" and str(ss) == "floor"
        self.success_share = None if str(ss) == "floor" else float(ss)
        self.floor_max = int(getattr(sc, "floor_max", 97))
        self.floor_min = int(getattr(sc, "floor_min", 32))
        self.lam = float(getattr(sc, "lam", 0.3))
        self.eps = float(getattr(sc, "eps", 0.05))
        self.window = int(getattr(sc, "window", 64))
        self.prior = float(getattr(sc, "prior", 0.5))

        self._K = int(cfg.n_stages)  # stage labels 0..K
        self._H1 = int(cfg.horizon) + 1
        self._n_slices = int(self._offline_buffer.cfg.batch_size)
        self._build_index()
        if self.floor:
            assert self.bucket_sizes[self._K] > 0, "success_share=floor needs demo success chunks"
            assert 0 <= self.floor_min <= self.floor_max <= self._n_slices
        self._s_on, self._n_on_starts, self._n3 = 0.0, 0, None

        self._p = np.full(self._K, self.prior)
        self._n_ep_seen = 0
        self._warned = set()
        self._set_weights(self.natural_weights() if self.floor else np.full(self._K + 1, 1.0 / (self._K + 1)))
        self._hist = np.zeros(self._K + 1, dtype=np.int64)  # since last metrics call
        self._draws = np.zeros(self._K + 1, dtype=np.int64)  # cumulative

    # -- index of valid chunk starts, bucketed by stage (computed once)
    def _build_index(self):
        rb = self._offline_buffer._buffer
        n = len(rb)
        data = rb._storage._storage  # TensorDict backing the LazyTensorStorage
        reward = data["reward"][:n].reshape(-1).cpu().numpy()
        episode = data["episode"][:n].reshape(-1).cpu().numpy()
        stage = np.zeros(n, dtype=np.int64)
        buckets = [[] for _ in range(self._K + 1)]
        for e in np.unique(episode):
            rows = np.nonzero(episode == e)[0]  # storage order == time order
            stage[rows] = relabel_episode(reward[rows])
            for j in range(len(rows) - self._H1 + 1):
                if rows[j + self._H1 - 1] - rows[j] == self._H1 - 1:  # contiguous, same episode
                    buckets[min(stage[rows[j]], self._K)].append(rows[j])
        self.row_stage = stage
        self.row_episode = episode
        self.buckets = [torch.as_tensor(b, dtype=torch.long) for b in buckets]
        self.bucket_sizes = np.array([len(b) for b in buckets])

    def natural_weights(self):
        """Stage proportions of valid chunk starts (what uniform sampling gives)."""
        return self.bucket_sizes / self.bucket_sizes.sum()

    def _set_weights(self, w):
        self.w = np.asarray(w, dtype=float)
        empty = [k for k in range(self._K + 1) if self.bucket_sizes[k] == 0 and self.w[k] > 0]
        for k in empty:
            if k not in self._warned:
                warnings.warn(f"StageAwareBuffer: demo stage {k} has no valid chunk starts; "
                              f"its weight is redistributed proportionally")
                self._warned.add(k)
        self.w_eff = redistribute_empty(self.w, self.bucket_sizes)
        self._w_t = torch.as_tensor(self.w_eff, dtype=torch.float)

    def set_pass_rates(self, p, n_episodes):
        """Called by the trainer after each finished batch of training episodes."""
        self._p = np.nan_to_num(np.asarray(p, dtype=float), nan=self.prior)
        self._n_ep_seen = int(n_episodes)
        if self.floor:
            self._s_on, self._n_on_starts = self.online_success_share()
            if self._n_ep_seen >= self.window:
                self._n3 = floor_n3(self._s_on, self._n_slices, self.floor_max, self.floor_min)
                w = adaptive_weights(self._p, self._n3 / self._n_slices, self.lam, self.eps)
                self._set_weights(w)
                rest = redistribute_empty(w[: self._K], self.bucket_sizes[: self._K])
                self._w_rest_t = torch.as_tensor(rest, dtype=torch.float)
            else:  # warmup: natural proportions, all 128 by Multinomial
                self._n3 = None
                self._set_weights(self.natural_weights())
        elif self.mode == "adaptive" and self._n_ep_seen >= self.window:
            self._set_weights(adaptive_weights(self._p, self.success_share, self.lam, self.eps))
        else:
            self._set_weights(np.full(self._K + 1, 1.0 / (self._K + 1)))

    def online_success_share(self):
        """(s_on, n valid online chunk starts): share of online chunk starts at the success stage."""
        if not hasattr(self, "_buffer"):
            return 0.0, 0
        rb = self._buffer
        n = len(rb)
        data = rb._storage._storage
        reward = data["reward"][:n].reshape(-1).float().cpu().numpy()
        episode = data["episode"][:n].reshape(-1).cpu().numpy()
        return success_share_of_starts(reward, episode, self._H1, self._K)

    def sample_demo_indices(self):
        """Storage row indices of the demo half, slice-major (n_slices * (H+1),) + chunk stages."""
        if self.floor and self._n3 is not None:  # exactly n3 success chunks, the rest by weight
            rest = torch.multinomial(self._w_rest_t, self._n_slices - self._n3, replacement=True)
            stages = torch.cat([torch.full((self._n3,), self._K, dtype=torch.long), rest])
        else:
            stages = torch.multinomial(self._w_t, self._n_slices, replacement=True)
        starts = torch.empty(self._n_slices, dtype=torch.long)
        for k in range(self._K + 1):
            m = stages == k
            c = int(m.sum())
            if c:
                b = self.buckets[k]
                starts[m] = b[torch.randint(len(b), (c,))]
        idx = (starts[:, None] + torch.arange(self._H1)[None, :]).reshape(-1)
        return idx, stages

    def sample(self, return_td=False):
        if return_td:
            raise NotImplementedError("TensorDict return not implemented for EnsembleBuffer")
        idx, stages = self.sample_demo_indices()
        cnt = np.bincount(stages.numpy(), minlength=self._K + 1)
        self._hist += cnt
        self._draws += cnt
        td = self._offline_buffer._buffer._storage[idx]
        td = td.view(-1, self._H1).permute(1, 0)  # same layout as Buffer.sample()
        obs0, action0, reward0, task0 = self._offline_buffer._prepare_batch(td)
        obs1, action1, reward1, task1 = Buffer.sample(self)  # online half, unchanged
        return (
            torch.cat([obs0, obs1], dim=1),
            torch.cat([action0, action1], dim=1),
            torch.cat([reward0, reward1], dim=1),
            torch.cat([task0, task1], dim=0) if task0 and task1 else None,
        )

    def sampler_metrics(self):
        """w_k, p_k, sampled-stage histogram since last call, reuse per chunk start."""
        out = {"sampler_n_episodes": self._n_ep_seen}
        h = self._hist / max(1, self._hist.sum())
        for k in range(self._K + 1):
            out[f"sampler_w{k}"] = float(self.w_eff[k])
            out[f"sampler_hist{k}"] = float(h[k])
            out[f"sampler_reuse{k}"] = float(self._draws[k] / max(1, self.bucket_sizes[k]))
        for k in range(self._K):
            out[f"sampler_p{k}"] = float(self._p[k])
        if self.floor:  # extra columns only for success_share=floor
            out["sampler_s_on"] = float(self._s_on)
            out["sampler_n_on_starts"] = int(self._n_on_starts)
            out["sampler_n3"] = float(self._n3 if self._n3 is not None else self._n_slices * self.w_eff[self._K])
        self._hist[:] = 0
        return out
