"""Needle optimization with gradual evolution (the reference synthesis method).

This is an independent implementation of the needle technique of Tikhonravov,
Trubetskov and DeBell [Appl. Opt. 35, 5493 (1996)] combined with a simple form
of gradual evolution [Tikhonravov & Trubetskov, Appl. Opt. 51, 7319 (2012)].
It is *not* OptiLayer; it is a transparent baseline that follows the published
algorithm and counts every transfer-matrix evaluation, so it can be compared
with the tensor method at equal cost.

Algorithm
---------
1. Start from a single quarter-wave layer of the lowest-index allowed material.
2. Refine all thicknesses with L-BFGS-B (batched central differences).
3. Clean up: drop layers thinner than `d_drop`, merge equal neighbours.
4. Needle step: evaluate the merit after inserting a needle of thickness
   `delta` of every admissible material at every position `z` (grid step
   `dz`) inside every layer, at every interface and at both boundaries.
   All candidates go through one batched TMM call. If the best candidate lowers
   the merit, insert it and go to 2.
5. Otherwise the design is needle-optimal. Gradual evolution: insert the best
   candidate with a finite thickness `d_evol` (even if it is locally worse)
   and go to 2. Stop after `max_evol` evolution steps without improvement, or
   when the budget is spent.

Every intermediate design with at most `n_max` layers is snapped to the
manufacturing rules (all layers at least `d_min`, total at most `t_max`),
re-refined within those bounds, and recorded. The best recorded design is
returned, so the output obeys the same rules as the tensor method.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

__all__ = ["needle_optimize", "needle_all_pairs"]


def _merit(p, mats, d, robust=None):
    M = np.asarray(mats, int)[None]
    D = np.asarray(d, float)[None]
    if robust is None:
        return float(p.merit(M, D)[0])
    return float(p.cvar_merit(M, D, **robust)[0])


def _merit_batch(p, Ms, Ds, robust=None):
    """Designs of equal length only."""
    if robust is None:
        return p.merit(Ms, Ds)
    return p.cvar_merit(Ms, Ds, **robust)


def _refine(p, mats, d, lo, hi, max_iter=80, eps=0.05, robust=None):
    mats = np.asarray(mats, int)
    x0 = np.clip(np.asarray(d, float), lo, hi)
    N = x0.size

    def fun(x):
        E = np.eye(N) * eps
        X = np.concatenate([x[None], np.clip(x[None] + E, lo, hi),
                            np.clip(x[None] - E, lo, hi)])
        v = _merit_batch(p, np.repeat(mats[None], 2 * N + 1, 0), X, robust)
        return float(v[0]), (v[1:N + 1] - v[N + 1:]) / (2 * eps)

    res = minimize(fun, x0, jac=True, method="L-BFGS-B",
                   bounds=[(lo, hi)] * N,
                   options=dict(maxiter=max_iter, ftol=1e-13, gtol=1e-11))
    x = np.clip(res.x, lo, hi)
    return x, _merit(p, mats, x, robust)


def _cleanup(mats, d, d_drop):
    m, t = list(mats), list(d)
    keep = [i for i in range(len(t)) if t[i] >= d_drop]
    m = [m[i] for i in keep]
    t = [t[i] for i in keep]
    i = 0
    while i < len(m) - 1:
        if m[i] == m[i + 1]:
            t[i] += t[i + 1]
            del m[i + 1], t[i + 1]
        else:
            i += 1
    return m, t


def _admissible(m_new, pos_layer, left, right, allowed, cap):
    """Can material m_new become a layer at index pos_layer (0 = outermost)?"""
    if m_new not in allowed and m_new != cap:
        return False
    if cap is not None and m_new == cap and pos_layer != 0:
        return False
    if left is not None and left == m_new:
        return False
    if right is not None and right == m_new:
        return False
    return True


def _candidates(mats, d, allowed, cap, dz, thick):
    """All single insertions of a layer of thickness `thick`.

    Returns a dict: length -> (list of mat arrays, list of thickness arrays).
    Insertion inside a layer gives length N+2, at an interface or boundary N+1.
    """
    N = len(mats)
    out = {}
    pool = list(allowed) + ([cap] if cap is not None else [])

    def add(mm, tt):
        L = len(mm)
        out.setdefault(L, ([], []))
        out[L][0].append(mm)
        out[L][1].append(tt)

    # inside layer i
    for i in range(N):
        zs = np.arange(dz, d[i] - dz / 2, dz)
        if cap is not None and mats[i] == cap:
            continue  # never split the cap layer
        for mn in pool:
            if mn == mats[i]:
                continue
            # the needle splits layer i; the piece above it keeps index i
            if cap is not None and mn == cap:
                continue  # a cap can never sit inside a layer
            for z in zs:
                mm = mats[:i] + [mats[i], mn, mats[i]] + mats[i + 1:]
                tt = d[:i] + [z, thick, d[i] - z] + d[i + 1:]
                add(mm, tt)
    # interfaces and boundaries: position q means the new layer gets index q
    for q in range(N + 1):
        left = mats[q - 1] if q > 0 else None
        right = mats[q] if q < N else None
        for mn in pool:
            if _admissible(mn, q, left, right, allowed, cap):
                if cap is not None and mats and mats[0] == cap and q == 0:
                    continue
                mm = mats[:q] + [mn] + mats[q:]
                tt = d[:q] + [thick] + d[q:]
                add(mm, tt)
    return out


def _count_materials(mats, cap):
    return len(set(m for m in mats if m != cap))


def needle_optimize(p, allowed, cap=None, n_max=8, t_max=None, d_min=None,
                    budget=40_000, delta=1.0, dz=2.0, d_drop=1.0,
                    d_evol=15.0, max_evol=6, wl0=None, robust=None,
                    max_materials=None, t_start=None, verbose=False):
    """Needle + gradual evolution over the materials in `allowed`.

    Returns dict(mat, thick, merit, calls, curve, n_layers).
    """
    d_min = p.d_min if d_min is None else d_min
    d_hi = p.d_max
    c0 = p.counter.calls
    used = lambda: p.counter.calls - c0  # noqa: E731

    allowed = list(allowed)
    wl0 = wl0 or float(np.median(p.wl))
    nre = np.array([np.interp(wl0, p.wl, p.n_pal[k].real) for k in range(p.K)])
    m0 = min(allowed, key=lambda k: nre[k])
    mats, d = [m0], [float(t_start) if t_start else wl0 / (4 * nre[m0])]

    best = dict(merit=np.inf, mat=None, thick=None)
    curve_c, curve_m = [], []
    no_improve = 0

    def record(mats, d):
        """Snap to the manufacturing rules, polish, keep if best."""
        m2, t2 = _cleanup(mats, d, d_min)
        if not m2 or len(m2) > n_max:
            return
        if max_materials and _count_materials(m2, cap) > max_materials:
            return
        x, f = _refine(p, m2, t2, d_min, d_hi, max_iter=60, robust=robust)
        if t_max is not None and x.sum() > t_max:
            x = x * (t_max / x.sum())
            if np.any(x < d_min):
                return
            f = _merit(p, m2, x, robust)
        if f < best["merit"]:
            best.update(merit=f, mat=np.array(m2), thick=np.array(x))
        curve_c.append(used())
        curve_m.append(best["merit"])

    while used() < budget:
        x, f = _refine(p, mats, d, 0.0, d_hi * 2, robust=robust)
        mats, d = _cleanup(mats, list(x), d_drop)
        f = _merit(p, mats, d, robust)
        prev_best = best["merit"]
        record(mats, d)
        if best["merit"] < prev_best * (1 - 1e-3):
            no_improve = 0
        if len(mats) > n_max + 2:
            break
        if used() >= budget:
            break

        cand = _candidates(mats, d, allowed, cap, dz, delta)
        best_c, best_v = None, np.inf
        for L, (Ms, Ts) in cand.items():
            Ms, Ts = np.array(Ms), np.array(Ts)
            if max_materials:
                ok = np.array([_count_materials(list(r), cap) <= max_materials
                               for r in Ms])
                Ms, Ts = Ms[ok], Ts[ok]
            if len(Ms) == 0:
                continue
            v = _merit_batch(p, Ms, Ts, robust)
            i = int(np.argmin(v))
            if v[i] < best_v:
                best_v, best_c = v[i], (list(Ms[i]), list(Ts[i]))
        if best_c is None:
            break
        if best_v < f - 1e-12:
            mats, d = best_c
            continue
        # needle-optimal: gradual evolution step
        no_improve += 1
        if no_improve > max_evol:
            break
        cand = _candidates(mats, d, allowed, cap, dz * 2, d_evol)
        best_c, best_v = None, np.inf
        for L, (Ms, Ts) in cand.items():
            Ms, Ts = np.array(Ms), np.array(Ts)
            if max_materials:
                ok = np.array([_count_materials(list(r), cap) <= max_materials
                               for r in Ms])
                Ms, Ts = Ms[ok], Ts[ok]
            if len(Ms) == 0:
                continue
            v = _merit_batch(p, Ms, Ts, robust)
            i = int(np.argmin(v))
            if v[i] < best_v:
                best_v, best_c = v[i], (list(Ms[i]), list(Ts[i]))
        if best_c is None:
            break
        mats, d = best_c
        if verbose:
            print(f"  evol {no_improve}: N={len(mats)} best={best['merit']:.5f} "
                  f"calls={used()}")

    return dict(mat=best["mat"], thick=best["thick"], merit=best["merit"],
                calls=used(), curve=(np.array(curve_c), np.array(curve_m)),
                n_layers=None if best["mat"] is None else len(best["mat"]))


def needle_multistart(p, allowed, cap=None, t_starts=(150, 250, 350, 450),
                      budget=40_000, **kw):
    """Needle from single-layer starts of several physical thicknesses.

    Scanning the starting thickness plays the role of gradual evolution in
    total optical thickness: each start converges to a needle-optimal design
    of a different total thickness. The budget is shared across starts.
    """
    best, total, curves = None, 0, []
    per = budget // len(t_starts)
    for ts in t_starts:
        r = needle_optimize(p, allowed, cap=cap, t_start=ts, budget=per, **kw)
        c, m = r["curve"]
        curves.append((c + total, m))
        total += r["calls"]
        if best is None or r["merit"] < best["merit"]:
            best = r
    cc = np.concatenate([c for c, _ in curves]) if curves else np.array([])
    mm = np.minimum.accumulate(np.concatenate([m for _, m in curves])) if curves else np.array([])
    out = dict(best)
    out.update(calls=total, curve=(cc, mm))
    return out


def needle_all_pairs(p, low_high_pairs, cap=None, **kw):
    """Run the needle once per admissible material pair: the exhaustive
    material-selection baseline. Returns (best result, per-pair list, calls)."""
    results = []
    total = 0
    for pair in low_high_pairs:
        r = needle_multistart(p, allowed=list(pair), cap=cap, max_materials=2, **kw)
        r["pair"] = tuple(pair)
        total += r["calls"]
        results.append(r)
    best = min(results, key=lambda r: r["merit"])
    return best, results, total
