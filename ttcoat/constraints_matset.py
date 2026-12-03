"""Process constraints on the *set* of materials in a stack.

A production coating run uses two, occasionally three, source materials.
`MaterialSetMPS` is a finite automaton over the QTT modes that enforces

* at most `max_materials` distinct materials in the stack,
* no two adjacent layers of the same material,
* an optional capping material (e.g. MgF2 in an evaporation process) that is
  admitted only as the outermost layer (layer 0, facing the incident medium)
  and is not counted against `max_materials`.

The state is (last material, bit-mask of materials used so far), so the bond
dimension is at most (K+1) 2^K and in practice the reachable count is far
smaller. Thickness bits do not change the state. The public interface matches
`constraints.FeasibilityMPS`, so `TTOpt` accepts either.
"""

from __future__ import annotations

import numpy as np

__all__ = ["MaterialSetMPS"]

_DEAD = -1


class MaterialSetMPS:
    def __init__(self, enc, max_materials=2, no_repeat=True, cap_idx=None):
        self.enc = enc
        self.K = enc.K
        self.M = int(max_materials)
        self.no_repeat = no_repeat
        self.cap = cap_idx
        self.n_mask = 2 ** self.K
        self.n_states = (self.K + 1) * self.n_mask
        self._build_backward()

    def _pack(self, last, mask):
        return last * self.n_mask + mask

    def _unpack(self, s):
        return s // self.n_mask, s % self.n_mask

    @property
    def start(self):
        return self._pack(self.K, 0)

    def step(self, state, slot_j, k):
        if state == _DEAD:
            return _DEAD
        kind, layer, _ = self.enc.slots[slot_j]
        if kind != "mat":
            return state
        last, mask = self._unpack(state)
        if self.no_repeat and last == k:
            return _DEAD
        if self.cap is not None and k == self.cap:
            if layer != 0:
                return _DEAD
            return self._pack(k, mask)
        mask2 = mask | (1 << k)
        if bin(mask2).count("1") > self.M:
            return _DEAD
        return self._pack(k, mask2)

    def _build_backward(self):
        D = self.enc.D
        ok = np.zeros((D + 1, self.n_states), dtype=bool)
        ok[D, :] = True
        for j in range(D - 1, -1, -1):
            for st in range(self.n_states):
                for k in range(int(self.enc.mode_sizes[j])):
                    nxt = self.step(st, j, k)
                    if nxt != _DEAD and ok[j + 1, nxt]:
                        ok[j, st] = True
                        break
        self._ok = ok
        # reachable states per bond (forward), for reporting
        reach = {self.start}
        self._reach = [1]
        for j in range(D):
            nxt = set()
            for st in reach:
                for k in range(int(self.enc.mode_sizes[j])):
                    s2 = self.step(st, j, k)
                    if s2 != _DEAD and ok[j + 1, s2]:
                        nxt.add(s2)
            reach = nxt
            self._reach.append(len(reach))

    def allowed(self, state, slot_j):
        out = []
        for k in range(int(self.enc.mode_sizes[slot_j])):
            nxt = self.step(state, slot_j, k)
            if nxt != _DEAD and self._ok[slot_j + 1, nxt]:
                out.append((k, nxt))
        return out

    def feasible(self, idx):
        idx = np.atleast_2d(np.asarray(idx, int))
        mats = idx[:, self.enc._mat_pos]
        out = np.ones(idx.shape[0], dtype=bool)
        for r in range(idx.shape[0]):
            st = self.start
            for i, k in enumerate(mats[r]):
                st = self.step(st, self.enc._mat_pos[i], int(k))
                if st == _DEAD:
                    out[r] = False
                    break
        return out

    def feasible_design(self, mat_idx):
        """Feasibility of a material sequence given directly (no encoding)."""
        st = self.start
        for i, k in enumerate(np.asarray(mat_idx, int)):
            st = self.step(st, self.enc._mat_pos[i], int(k))
            if st == _DEAD:
                return False
        return True

    def sample(self, n, rng=None):
        rng = np.random.default_rng(rng)
        out = np.zeros((n, self.enc.D), dtype=int)
        for r in range(n):
            st = self.start
            for j in range(self.enc.D):
                cand = self.allowed(st, j)
                k, st = cand[rng.integers(len(cand))]
                out[r, j] = k
        return out

    def repair(self, idx, rng=None):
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
        return dict(max_reachable=int(max(self._reach)),
                    state_space=self.n_states)

    def __repr__(self):
        return f"MaterialSetMPS(M={self.M}, cap={self.cap}, {self.bond_dimensions})"
