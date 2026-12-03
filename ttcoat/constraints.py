"""Manufacturability constraints as a feasibility tensor (contribution C2).

Each local constraint is a finite automaton that reads the QTT modes left to
right. The automaton *is* the MPS: its state count is the bond dimension, and
the product of its transition matrices is the rank-1-per-mode indicator tensor
C. Multiplying the merit tensor by C removes infeasible designs exactly,
without any penalty weight to tune.

Two things the automaton gives us that a penalty term cannot:

* an exact feasibility test, and
* a *sampler* that only ever produces feasible designs, via backward
  reachability, so no TMM call is ever wasted on an unmanufacturable stack.
"""

from __future__ import annotations

import numpy as np

__all__ = ["FeasibilityMPS", "soft_penalty"]

_DEAD = -1


class FeasibilityMPS:
    """Feasibility automaton over the modes of a `QTTEncoder`.

    Parameters
    ----------
    enc : QTTEncoder
    no_repeat : forbid the same material in adjacent layers (bond dim K)
    alternate : force a high/low alternation given `high_idx` (bond dim 2)
    high_idx : indices of the high-index materials in the palette
    max_total_nm : total physical thickness budget (bond dim = n_buckets)
    max_time_s : deposition-time budget, using each material's rate
    rates : (K,) deposition rates in nm/s, required for `max_time_s`
    void_idx : index of the 'off' material, exempt from the repeat rule
    n_buckets : resolution of the cumulative-resource bond
    """

    def __init__(self, enc, no_repeat=False, alternate=False, high_idx=(),
                 max_total_nm=None, max_time_s=None, rates=None,
                 void_idx=None, n_buckets=48):
        if enc.order != "layer" and (max_total_nm or max_time_s):
            raise ValueError("budget constraints require order='layer'")
        self.enc = enc
        self.no_repeat = no_repeat
        self.alternate = alternate
        self.high = set(int(i) for i in high_idx)
        self.max_total = max_total_nm
        self.max_time = max_time_s
        self.rates = None if rates is None else np.asarray(rates, float)
        self.void = void_idx

        # The thickness bond is exact, not bucketed. Total thickness is
        #     N*d_min + Delta * sum_i level_i,
        # and every level is an integer, so the state can carry the running
        # integer sum of levels. Its cap is the bond dimension.
        self.nb_t = 1
        self.level_max = None
        if max_total_nm is not None:
            slack = max_total_nm - enc.N * enc.d_min
            if slack < 0:
                raise ValueError("thickness budget below N*d_min")
            self.level_max = int(np.floor(slack / enc.resolution_nm + 1e-9))
            if self.level_max + 1 > 8192:
                raise ValueError("thickness bond too large; lower `bits` "
                                 "or raise `d_min`")
            self.nb_t = self.level_max + 1

        # The time bond stays bucketed: per-material rates make the increments
        # non-integer, so this bond is an approximation and is documented as one.
        self.nb_s = n_buckets if max_time_s else 1
        self.K = enc.K
        self.n_states = (self.K + 1) * self.nb_t * self.nb_s
        self._build_backward()

    # -- state packing ------------------------------------------------------
    def _pack(self, last, bt, bs):
        return (last * self.nb_t + bt) * self.nb_s + bs

    def _unpack(self, s):
        bs = s % self.nb_s
        s //= self.nb_s
        bt = s % self.nb_t
        return s // self.nb_t, bt, bs

    @property
    def start(self):
        return self._pack(self.K, 0, 0)  # K == 'no previous material'

    # -- transition ---------------------------------------------------------
    def step(self, state, slot_j, k):
        """Read value `k` at mode `slot_j`. Returns the new state or _DEAD."""
        if state == _DEAD:
            return _DEAD
        kind, layer, s = self.enc.slots[slot_j]
        last, bt, bs = self._unpack(state)

        if kind == "mat":
            if self.no_repeat and last == k and (self.void is None or k != self.void):
                return _DEAD
            if self.alternate and last != self.K:
                if (k in self.high) == (last in self.high):
                    return _DEAD
            bs2 = self._add_s(bs, self.enc.d_min, k)
            if bs2 is None:
                return _DEAD
            return self._pack(k, bt, bs2)  # d_min is a constant, already budgeted

        # a thickness bit contributes independently of the other bits
        if k == 0:
            return state
        lev = 2 ** (self.enc.b - 1 - s)
        dd = self.enc.resolution_nm * lev
        bt2 = bt if self.level_max is None else bt + lev
        if self.level_max is not None and bt2 > self.level_max:
            return _DEAD
        bs2 = self._add_s(bs, dd, last)
        if bs2 is None:
            return _DEAD
        return self._pack(last, bt2, bs2)

    def _add_s(self, bs, dd, mat):
        if self.max_time is None:
            return 0
        rate = self.rates[mat] if mat < self.K else self.rates.max()
        step = self.max_time / self.nb_s
        nb = bs + int(np.floor((dd / rate) / step + 1e-12))
        return None if nb >= self.nb_s else nb

    # -- backward reachability ---------------------------------------------
    def _build_backward(self):
        D = self.enc.D
        ok = np.zeros((D + 1, self.n_states), dtype=bool)
        ok[D, :] = True
        for j in range(D - 1, -1, -1):
            n_k = int(self.enc.mode_sizes[j])
            for st in range(self.n_states):
                for k in range(n_k):
                    nxt = self.step(st, j, k)
                    if nxt != _DEAD and ok[j + 1, nxt]:
                        ok[j, st] = True
                        break
        self._ok = ok

    def allowed(self, state, slot_j):
        """Values at mode `slot_j` that keep a feasible completion alive."""
        out = []
        for k in range(int(self.enc.mode_sizes[slot_j])):
            nxt = self.step(state, slot_j, k)
            if nxt != _DEAD and self._ok[slot_j + 1, nxt]:
                out.append((k, nxt))
        return out

    # -- public API ---------------------------------------------------------
    def feasible(self, idx):
        """Boolean mask over a batch of full multi-indices."""
        idx = np.atleast_2d(np.asarray(idx, int))
        out = np.ones(idx.shape[0], dtype=bool)
        for r in range(idx.shape[0]):
            st = self.start
            for j in range(self.enc.D):
                st = self.step(st, j, idx[r, j])
                if st == _DEAD:
                    out[r] = False
                    break
        return out

    def sample(self, n, rng=None):
        """Draw `n` uniformly-random *feasible* multi-indices."""
        rng = np.random.default_rng(rng)
        D = self.enc.D
        out = np.zeros((n, D), dtype=int)
        for r in range(n):
            st = self.start
            for j in range(D):
                cand = self.allowed(st, j)
                if not cand:  # cannot happen if the constraint set is satisfiable
                    raise RuntimeError("constraint set is empty")
                k, st = cand[rng.integers(len(cand))]
                out[r, j] = k
        return out

    def repair(self, idx, rng=None):
        """Snap a batch of indices onto the feasible set, mode by mode."""
        rng = np.random.default_rng(rng)
        idx = np.atleast_2d(np.asarray(idx, int)).copy()
        for r in range(idx.shape[0]):
            st = self.start
            for j in range(self.enc.D):
                cand = self.allowed(st, j)
                keys = [c[0] for c in cand]
                if idx[r, j] in keys:
                    st = cand[keys.index(idx[r, j])][1]
                else:
                    k, st = cand[rng.integers(len(cand))]
                    idx[r, j] = k
        return idx

    @property
    def bond_dimensions(self):
        """Reachable-state count per bond, i.e. the MPS bond dimension."""
        return dict(no_repeat=self.K if self.no_repeat else 1,
                    alternate=2 if self.alternate else 1,
                    thickness_budget=self.nb_t,
                    time_budget=self.nb_s,
                    total=self.n_states)

    def __repr__(self):
        return f"FeasibilityMPS(states={self.n_states}, {self.bond_dimensions})"


def soft_penalty(problem, mat_idx, thick, max_total_nm=None, no_repeat=False,
                 mu=1.0):
    """Soft-penalty baseline used to argue for C2.

    Returns the additive penalty a conventional method would bolt onto the
    merit. `mu` is exactly the hyper-parameter the tensor formulation does not
    need.
    """
    mat_idx = np.atleast_2d(mat_idx)
    thick = np.atleast_2d(thick)
    pen = np.zeros(thick.shape[0])
    if max_total_nm is not None:
        over = np.clip(thick.sum(axis=1) - max_total_nm, 0.0, None)
        pen += mu * (over / max_total_nm) ** 2
    if no_repeat:
        rep = (mat_idx[:, 1:] == mat_idx[:, :-1]).sum(axis=1)
        pen += mu * rep / max(1, mat_idx.shape[1] - 1)
    return pen
