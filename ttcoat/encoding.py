"""Quantics (QTT) encoding of a coating design.

A design is (material, thickness) per layer. The material is one mode of size
K; the thickness is `b` binary modes, so the tensor order is D = N(1+b) but
every mode is tiny. That is what makes the TT-cross cost O(D n r^2) cheap
(section 3.3).

Two mode orderings are supported, and comparing them is one of the ablations
the plan asks for:

* ``layer``  m1 b1..bb m2 b1..bb ...   keeps neighbouring layers adjacent
* ``scale``  m1..mN, MSB of all layers, next bit of all layers, ...
"""

from __future__ import annotations

import numpy as np

__all__ = ["QTTEncoder"]


class QTTEncoder:
    def __init__(self, n_layers, n_materials, bits=8, d_min=10.0, d_max=250.0,
                 order="layer"):
        self.N = int(n_layers)
        self.K = int(n_materials)
        self.b = int(bits)
        self.d_min = float(d_min)
        self.d_max = float(d_max)
        self.order = order

        slots = []
        if order == "layer":
            for i in range(self.N):
                slots.append(("mat", i, 0))
                for s in range(self.b):
                    slots.append(("bit", i, s))
        elif order == "scale":
            for i in range(self.N):
                slots.append(("mat", i, 0))
            for s in range(self.b):
                for i in range(self.N):
                    slots.append(("bit", i, s))
        else:
            raise ValueError("order must be 'layer' or 'scale'")

        self.slots = slots
        self.D = len(slots)
        self.mode_sizes = np.array(
            [self.K if s[0] == "mat" else 2 for s in slots], dtype=int)

        self._mat_pos = np.array([j for j, s in enumerate(slots) if s[0] == "mat"])
        self._bit_pos = np.zeros((self.N, self.b), dtype=int)
        for j, s in enumerate(slots):
            if s[0] == "bit":
                self._bit_pos[s[1], s[2]] = j
        # bit s is the s-th most significant bit
        self._pow = (2 ** (self.b - 1 - np.arange(self.b))).astype(float)
        self._scale = (self.d_max - self.d_min) / (2 ** self.b - 1)

    # -- index <-> design ---------------------------------------------------
    def decode(self, idx):
        """(B, D) integer multi-index -> (mat_idx (B,N), thickness (B,N))."""
        idx = np.atleast_2d(np.asarray(idx, int))
        mat = idx[:, self._mat_pos]                       # (B, N)
        bits = idx[:, self._bit_pos.ravel()].reshape(-1, self.N, self.b)
        level = bits @ self._pow                          # (B, N)
        thick = self.d_min + self._scale * level
        return mat, thick

    def encode(self, mat_idx, thick):
        """Nearest lattice multi-index for a continuous design."""
        mat_idx = np.atleast_2d(np.asarray(mat_idx, int))
        thick = np.atleast_2d(np.asarray(thick, float))
        level = np.rint((np.clip(thick, self.d_min, self.d_max) - self.d_min)
                        / self._scale).astype(int)
        idx = np.zeros((mat_idx.shape[0], self.D), dtype=int)
        idx[:, self._mat_pos] = mat_idx
        for s in range(self.b):
            bit = (level >> (self.b - 1 - s)) & 1
            idx[:, self._bit_pos[:, s]] = bit
        return idx

    def random(self, n, rng=None):
        rng = np.random.default_rng(rng)
        return (rng.random((n, self.D)) * self.mode_sizes).astype(int)

    @property
    def resolution_nm(self):
        return self._scale

    def __repr__(self):
        return (f"QTTEncoder(N={self.N}, K={self.K}, b={self.b}, D={self.D}, "
                f"order='{self.order}', dd={self.resolution_nm:.2f} nm)")
