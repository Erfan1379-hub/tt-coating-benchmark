"""Maximum-volume submatrix selection (Goreinov et al.).

`maxvol` returns r row indices of an n x r matrix whose r x r submatrix has
near-maximal determinant in absolute value. This is the greedy rule that lets
TT-cross pick informative fibres without ever forming the full tensor.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import lu, solve

__all__ = ["maxvol", "rect_maxvol"]


def maxvol(A, tol=1.05, max_iter=100, forbid=None):
    """Square maxvol on an (n, r) matrix. Returns r row indices."""
    A = np.asarray(A, dtype=float)
    n, r = A.shape
    if n <= r:
        return np.arange(n)

    mask = np.ones(n, dtype=bool)
    if forbid is not None:
        mask[forbid] = False
        if mask.sum() < r:  # not enough allowed rows, fall back
            mask[:] = True

    idx_pool = np.flatnonzero(mask)
    Ap = A[idx_pool]
    _, _, U = lu(Ap.T)  # pivoted LU of the transpose gives good starting rows
    P, _, _ = lu(Ap)
    start = np.argsort(-np.abs(P).argmax(axis=0))[:r]
    I = idx_pool[np.unique(start)[:r]] if len(np.unique(start)) >= r else idx_pool[:r]
    if len(I) < r:
        I = idx_pool[:r]

    try:
        B = A @ np.linalg.pinv(A[I])
    except np.linalg.LinAlgError:
        return idx_pool[:r]
    if not np.all(np.isfinite(B)):
        return np.asarray(I, dtype=int)

    for _ in range(max_iter):
        Bm = np.where(mask[:, None], np.abs(B), 0.0)
        i, j = np.unravel_index(np.argmax(Bm), Bm.shape)
        # stop on convergence, and also when the pivot is numerically unusable
        # (rank-deficient transformed fibre): the swap would overflow
        if Bm[i, j] <= tol or not np.isfinite(Bm[i, j]) or Bm[i, j] > 1e12:
            break
        # rank-one update of B after swapping row I[j] for row i
        bj = B[:, j].copy()
        bj[i] -= 1.0
        B -= np.outer(bj, B[i] - np.eye(r)[j]) / B[i, j]
        I[j] = i
    return np.asarray(I, dtype=int)


def rect_maxvol(A, r_extra=0, **kw):
    """maxvol plus a few extra rows with the largest residual norm.

    A cheap stand-in for rectangular maxvol: the extra rows raise the
    effective rank without another QR.
    """
    I = maxvol(A, **kw)
    if r_extra <= 0:
        return I
    n = A.shape[0]
    rest = np.setdiff1d(np.arange(n), I)
    if rest.size == 0:
        return I
    try:
        C = A[rest] @ np.linalg.pinv(A[I])
        res = np.linalg.norm(A[rest] - C @ A[I], axis=1)
    except np.linalg.LinAlgError:
        res = np.linalg.norm(A[rest], axis=1)
    extra = rest[np.argsort(-res)[:r_extra]]
    return np.concatenate([I, extra])
