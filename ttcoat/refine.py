"""Continuous refinement of the thicknesses (step 13 of the algorithm).

TT-cross returns a point on the QTT lattice. L-BFGS-B then polishes the
thicknesses off-lattice with the materials frozen. The gradient is a batched
central difference: all 2N perturbed designs go through the TMM in a single
vectorised call, so the extra cost is counted honestly and stays small.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

__all__ = ["refine_thickness"]


def refine_thickness(problem, mat_idx, thick, max_iter=120, eps=0.05,
                     history=None, robust=None):
    """Polish `thick` with L-BFGS-B. Returns (thick*, merit*, n_calls)."""
    mat_idx = np.asarray(mat_idx, int).ravel()
    x0 = np.asarray(thick, float).ravel()
    N = x0.size
    M = np.repeat(mat_idx[None], 1, axis=0)
    n0 = problem.counter.calls

    def _f(x):
        if robust is None:
            return float(problem.merit(M, x[None])[0])
        return float(problem.cvar_merit(M, x[None], **robust)[0])

    def fun(x):
        f = _f(x)
        if history is not None:
            history.append((problem.counter.calls - n0, f))
        # batched central differences
        E = np.eye(N) * eps
        pert = np.concatenate([x[None] + E, x[None] - E], axis=0)
        pert = np.clip(pert, problem.d_min, problem.d_max)
        vals = problem.merit(np.repeat(mat_idx[None], 2 * N, axis=0), pert)
        g = (vals[:N] - vals[N:]) / (2.0 * eps)
        return f, g

    res = minimize(fun, x0, jac=True, method="L-BFGS-B",
                   bounds=[(problem.d_min, problem.d_max)] * N,
                   options=dict(maxiter=max_iter, ftol=1e-12, gtol=1e-10))
    xb = np.clip(res.x, problem.d_min, problem.d_max)
    return xb, _f(xb), problem.counter.calls - n0
