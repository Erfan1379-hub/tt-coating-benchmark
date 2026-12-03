"""TT-cross optimisation of the merit tensor (contribution C1).

The tensor is never built. Each sweep evaluates fibres, applies a monotone
transform Phi that sharpens good values, takes a QR, and picks new index sets
with maxvol. The optimiser tracks the best entry it has ever evaluated, which
is what we actually return.

Why Phi is needed: TT-cross approximates a tensor, it does not minimise one.
Phi turns "approximate the tensor well" into "resolve the low region well"
(section 3.6). Its temperature tau is the main hyper-parameter.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .maxvol import maxvol

__all__ = ["TTOpt", "TTResult"]


@dataclass
class TTResult:
    idx: np.ndarray
    merit: float
    history_calls: list = field(default_factory=list)
    history_merit: list = field(default_factory=list)
    ranks: list = field(default_factory=list)
    n_calls: int = 0
    cache_hits: int = 0

    def curve(self):
        return np.asarray(self.history_calls), np.asarray(self.history_merit)


def _phi(y, kind, tau):
    """Monotone decreasing transform: small merit -> large weight."""
    y = np.asarray(y, float)
    finite = np.isfinite(y)
    out = np.zeros_like(y)
    if not finite.any():
        return out
    if kind == "none":
        out[finite] = -y[finite]
        return out
    if kind == "rank":
        order = np.argsort(np.argsort(y[finite]))
        m = finite.sum()
        out[finite] = np.exp(-order / max(1.0, tau * m))
        return out
    y0 = y[finite].min()
    scale = tau * (np.median(y[finite]) - y0 + 1e-12)
    out[finite] = np.exp(-(y[finite] - y0) / max(scale, 1e-12))
    return out


class TTOpt:
    """Rank-adaptive TT-cross minimiser over a discrete multi-index space.

    Parameters
    ----------
    func : callable, (B, D) int array -> (B,) merit
    enc : QTTEncoder (only `D` and `mode_sizes` are used)
    rank : starting TT rank
    sweeps : number of forward+backward sweeps
    phi : 'exp', 'rank' or 'none'
    tau, tau_end : temperature schedule, geometric between the two
    budget : hard cap on evaluated designs
    cons : optional FeasibilityMPS
    """

    def __init__(self, func, enc, rank=4, sweeps=6, phi="exp", tau=1.0,
                 tau_end=None, budget=200_000, cons=None, rng=None,
                 rank_adapt=True, rank_max=16, rank_step=2, tol=1e-4,
                 use_cache=True, verbose=False, seeds=None, on_sweep=None):
        self.func = func
        self.enc = enc
        self.D = enc.D
        self.n = np.asarray(enc.mode_sizes, int)
        self.rank = int(rank)
        self.sweeps = int(sweeps)
        self.phi = phi
        self.tau0 = float(tau)
        self.tau1 = float(tau if tau_end is None else tau_end)
        self.budget = int(budget)
        self.cons = cons
        self.rng = np.random.default_rng(rng)
        self.rank_adapt = rank_adapt
        self.rank_max = int(rank_max)
        self.rank_step = int(rank_step)
        self.tol = float(tol)
        self.use_cache = use_cache
        self.verbose = verbose
        self.seeds = None if seeds is None else np.atleast_2d(np.asarray(seeds, int))
        self.on_sweep = on_sweep

        self._cache = {}
        self.n_calls = 0
        self.cache_hits = 0
        self.best_val = np.inf
        self.best_idx = None
        self.hist_c, self.hist_m = [], []

    # -- evaluation ---------------------------------------------------------
    def _eval(self, idx):
        idx = np.atleast_2d(idx)
        vals = np.empty(idx.shape[0])
        todo, keys = [], []
        for r in range(idx.shape[0]):
            key = idx[r].tobytes() if self.use_cache else None
            if key is not None and key in self._cache:
                vals[r] = self._cache[key]
                self.cache_hits += 1
            else:
                todo.append(r)
                keys.append(key)
        if todo:
            sub = idx[todo]
            if self.cons is not None:
                ok = self.cons.feasible(sub)
                out = np.full(len(todo), np.inf)
                if ok.any():
                    out[ok] = self.func(sub[ok])
                    self.n_calls += int(ok.sum())
            else:
                out = self.func(sub)
                self.n_calls += len(todo)
            for r, k, v in zip(todo, keys, out):
                vals[r] = v
                if k is not None:
                    self._cache[k] = v

        b = int(np.argmin(vals))
        if vals[b] < self.best_val:
            self.best_val = float(vals[b])
            self.best_idx = idx[b].copy()
        self.hist_c.append(self.n_calls)
        self.hist_m.append(self.best_val)
        return vals

    # -- index-set bookkeeping ---------------------------------------------
    def _init_sets(self):
        r = self.rank
        if self.cons is not None:
            seed = self.cons.sample(max(r, 4) * 2, self.rng)
        else:
            seed = (self.rng.random((max(r, 4) * 2, self.D))
                    * self.n).astype(int)
        if self.seeds is not None and self.seeds.size:
            good = self.seeds
            if self.cons is not None:
                good = self.cons.repair(good, self.rng)
            self._eval(good)              # the incumbent starts from a real design
            seed = np.concatenate([good, seed], axis=0)
        self.I_left = [np.zeros((1, 0), dtype=int)] + [None] * self.D
        self.I_right = [None] * (self.D + 1)
        self.I_right[self.D] = np.zeros((1, 0), dtype=int)
        for s in range(1, self.D):
            pick = seed[self.rng.integers(0, seed.shape[0], r)]
            self.I_right[s] = pick[:, s:]
        for s in range(1, self.D):
            pick = seed[self.rng.integers(0, seed.shape[0], r)]
            self.I_left[s] = pick[:, :s]

    def _fiber(self, s):
        """All (left x mode x right) indices at core s, as a full index array."""
        L = self.I_left[s]
        R = self.I_right[s + 1]
        nk = self.n[s]
        rl, rr = L.shape[0], R.shape[0]
        left = np.repeat(L, nk * rr, axis=0)
        mid = np.tile(np.repeat(np.arange(nk), rr), rl)[:, None]
        right = np.tile(R, (rl * nk, 1))
        full = np.concatenate([left, mid, right], axis=1)
        return full, rl, nk, rr

    def _anchor_best(self):
        """Keep the incumbent inside the index sets.

        Without this the cross can drift away from the best point it has
        already paid for. Pinning one row of every index set to the incumbent
        costs nothing and makes the sweeps monotone in practice.
        """
        if self.best_idx is None:
            return
        for s in range(1, self.D):
            if self.I_left[s] is not None and self.I_left[s].shape[0] > 0:
                self.I_left[s] = self.I_left[s].copy()
                self.I_left[s][0] = self.best_idx[:s]
            if self.I_right[s] is not None and self.I_right[s].shape[0] > 0:
                self.I_right[s] = self.I_right[s].copy()
                self.I_right[s][0] = self.best_idx[s:]

    # -- main loop ----------------------------------------------------------
    def optimize(self):
        self._init_sets()
        ranks = []
        prev_best = np.inf

        for sw in range(self.sweeps):
            frac = sw / max(1, self.sweeps - 1)
            tau = self.tau0 * (self.tau1 / self.tau0) ** frac

            for direction in ("fwd", "bwd"):
                order = range(self.D) if direction == "fwd" else range(self.D - 1, -1, -1)
                for s in order:
                    if self.n_calls >= self.budget:
                        break
                    full, rl, nk, rr = self._fiber(s)
                    vals = self._eval(full)
                    W = _phi(vals, self.phi, tau)

                    if direction == "fwd":
                        M = W.reshape(rl * nk, rr)
                        rows = full[:, : s + 1].reshape(rl * nk, rr, s + 1)[:, 0, :]
                    else:
                        M = W.reshape(rl, nk * rr).T
                        cols = full.reshape(rl, nk * rr, self.D)[0, :, s:]
                        rows = cols

                    good = np.isfinite(M).all(axis=1) & (np.abs(M).sum(axis=1) > 0)
                    if good.sum() < 2:
                        good = np.ones(M.shape[0], dtype=bool)
                    Msub = M[good]
                    rsub = rows[good]

                    r_target = min(self.rank, Msub.shape[0])
                    Q, _ = np.linalg.qr(Msub)
                    Q = Q[:, :r_target] if Q.shape[1] >= r_target else Q
                    sel = maxvol(Q)
                    sel = np.unique(sel)[:r_target]
                    new = rsub[sel]

                    if direction == "fwd" and s + 1 <= self.D - 1:
                        self.I_left[s + 1] = new
                    elif direction == "bwd" and s >= 1:
                        self.I_right[s] = new

                if self.n_calls >= self.budget:
                    break

            if self.on_sweep is not None and self.best_idx is not None:
                got = self.on_sweep(self.best_idx.copy(), self.best_val)
                if got is not None:
                    idx, val, extra = got
                    self.n_calls += int(extra)
                    if val < self.best_val:
                        self.best_val, self.best_idx = float(val), np.asarray(idx, int)
                    self.hist_c.append(self.n_calls)
                    self.hist_m.append(self.best_val)
            self._anchor_best()
            ranks.append(self.rank)
            if self.verbose:
                print(f"  sweep {sw + 1}/{self.sweeps}  r={self.rank}  "
                      f"calls={self.n_calls}  best={self.best_val:.5g}")

            gain = prev_best - self.best_val
            prev_best = self.best_val
            if self.rank_adapt and gain < self.tol and self.rank < self.rank_max:
                self.rank = min(self.rank_max, self.rank + self.rank_step)
            if self.n_calls >= self.budget:
                break

        return TTResult(idx=self.best_idx, merit=self.best_val,
                        history_calls=self.hist_c, history_merit=self.hist_m,
                        ranks=ranks, n_calls=self.n_calls,
                        cache_hits=self.cache_hits)
