"""Rank and entanglement analysis of the merit tensor (contribution C3).

For a small enough design space the merit tensor can be built in full. Treating
the normalised transform Phi(Y) as a quantum state, the singular values at each
bipartition give an entanglement entropy S_i that measures how strongly the
layers before the cut are correlated with the layers after it.

Small S_i means a greedy layer-by-layer design would work. Large S_i means the
stack has to be optimised globally. That reading is what turns "we applied a
tensor method" into a statement about the physics.
"""

from __future__ import annotations

import itertools

import numpy as np

from .ttopt import _phi

__all__ = ["full_merit_tensor", "cut_spectra", "entropy_profile",
           "effective_ranks", "tt_svd_ranks", "layer_cut_positions"]


def full_merit_tensor(problem, enc, batch=8192, transform=None, tau=1.0):
    """Enumerate the whole discretised design space. Toy problems only.

    Returns the merit values reshaped to the QTT mode grid.
    """
    sizes = np.asarray(enc.mode_sizes, int)
    total = int(np.prod(sizes.astype(object)))
    if total > 4_000_000:
        raise MemoryError(f"{total:.3g} entries is too many to enumerate")

    grids = [np.arange(s) for s in sizes]
    out = np.empty(total)
    it = itertools.product(*grids)
    pos = 0
    while pos < total:
        chunk = np.array(list(itertools.islice(it, batch)), dtype=int)
        m, d = enc.decode(chunk)
        out[pos:pos + chunk.shape[0]] = problem.merit(m, d)
        pos += chunk.shape[0]
    Y = out.reshape(tuple(sizes))
    if transform is not None:
        Y = _phi(Y.ravel(), transform, tau).reshape(Y.shape)
    return Y


def cut_spectra(Y, normalise=True):
    """Singular values at every bipartition of a dense tensor."""
    sizes = Y.shape
    D = len(sizes)
    A = np.asarray(Y, float)
    if normalise:
        nrm = np.linalg.norm(A)
        if nrm > 0:
            A = A / nrm
    out = []
    left = 1
    for j in range(D - 1):
        left *= sizes[j]
        mat = A.reshape(left, -1)
        sv = np.linalg.svd(mat, compute_uv=False)
        out.append(sv)
    return out


def entropy_profile(spectra):
    """von Neumann entropy of each cut, in nats."""
    S = []
    for sv in spectra:
        p = sv ** 2
        p = p / max(p.sum(), 1e-300)
        p = p[p > 1e-15]
        S.append(float(-np.sum(p * np.log(p))))
    return np.asarray(S)


def effective_ranks(spectra, eps=1e-2):
    """Smallest rank whose truncation error stays under `eps` (relative)."""
    r = []
    for sv in spectra:
        e = np.cumsum(sv[::-1] ** 2)[::-1]
        tot = max(float(np.sum(sv ** 2)), 1e-300)
        keep = np.flatnonzero(np.sqrt(e / tot) <= eps)
        r.append(int(keep[0]) if keep.size else int(sv.size))
    return np.asarray(r)


def tt_svd_ranks(Y, eps=1e-2):
    """TT-SVD ranks of a dense tensor at a given relative accuracy."""
    sizes = Y.shape
    D = len(sizes)
    delta = eps / np.sqrt(max(D - 1, 1)) * np.linalg.norm(Y)
    C = np.asarray(Y, float).copy()
    ranks = [1]
    for k in range(D - 1):
        C = C.reshape(ranks[-1] * sizes[k], -1)
        U, s, Vt = np.linalg.svd(C, full_matrices=False)
        tail = np.cumsum(s[::-1] ** 2)[::-1]
        keep = np.flatnonzero(np.sqrt(tail) <= delta)
        r = int(keep[0]) if keep.size else int(s.size)
        r = max(1, min(r, s.size))
        ranks.append(r)
        C = (np.diag(s[:r]) @ Vt[:r])
    ranks.append(1)
    return np.asarray(ranks)


def layer_cut_positions(enc):
    """Mode positions whose cut separates layer i from layer i+1.

    Only meaningful for the layer-major ordering, where a physical cut is a
    single bond of the tensor train.
    """
    if enc.order != "layer":
        raise ValueError("physical layer cuts require order='layer'")
    per = 1 + enc.b
    return np.array([(i + 1) * per - 1 for i in range(enc.N - 1)])
