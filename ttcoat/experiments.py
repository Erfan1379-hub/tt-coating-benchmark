"""High-level experiment runners.

These wrap the pieces into the four things the papers actually need: a single
TT run, a seed study against the baselines at equal budget, an ablation grid,
and the rank/entanglement study.
"""

from __future__ import annotations

import time

import numpy as np

from .baselines import BASELINES
from .constraints import FeasibilityMPS
from .encoding import QTTEncoder
from .entanglement import (cut_spectra, effective_ranks, entropy_profile,
                           full_merit_tensor, layer_cut_positions)
from .refine import refine_thickness
from .ttopt import TTOpt

__all__ = ["run_tt", "run_tt_restart", "qwot_seeds", "seed_study", "ablation_grid", "rank_study",
           "constraint_experiment", "monte_carlo_tolerance", "summarise"]


def _merit_fn(problem, enc, robust=None, fixed_mat=None, penalty=None):
    """Merit as seen by the search. `penalty(M, T)` is added when given; it is
    the soft-penalty comparison arm of the constraint experiment."""
    def f(idx):
        m, d = enc.decode(idx)
        if fixed_mat is not None:
            m = np.repeat(np.asarray(fixed_mat, int)[None], m.shape[0], axis=0)
        v = problem.merit(m, d) if robust is None else problem.cvar_merit(m, d, **robust)
        if penalty is not None:
            v = v + penalty(m, d)
        return v
    return f


def qwot_seeds(problem, enc, n=8, rng=None, wl0=None):
    """Quarter-wave starting designs, one of the initialisation ablations.

    Each seed alternates two randomly drawn materials and sets every layer to a
    quarter wave at the reference wavelength. This is the stack a coating
    engineer would sketch by hand.
    """
    rng = np.random.default_rng(rng)
    wl0 = wl0 or float(np.median(problem.wl))
    n_re = np.array([np.interp(wl0, problem.wl, problem.n_pal[k].real)
                     for k in range(problem.K)])
    out = []
    for _ in range(n):
        a, b = rng.choice(problem.K, size=2, replace=problem.K < 2)
        m = np.where(np.arange(problem.n_layers) % 2 == 0, a, b)
        d = wl0 / (4.0 * n_re[m])
        d = np.clip(d, problem.d_min, problem.d_max)
        out.append(enc.encode(m, d)[0])
    return np.array(out, dtype=int)


def run_tt(problem, bits=8, rank=4, sweeps=6, budget=20_000, order="layer",
           phi="exp", tau=1.0, tau_end=0.15, seed=0, cons=None, refine=True,
           robust=None, verbose=False, init="random", n_seed=8,
           polish_every=0, polish_iter=25, fixed_materials=None, penalty=None,
           **tt_extra):
    """One TT-cross run, optionally followed by L-BFGS polishing.

    `fixed_materials` freezes the material sequence and searches thicknesses
    only. That variant exists so TT can be compared head to head with CMA-ES
    and simulated annealing, which are given the same frozen sequence.
    """
    problem.counter.reset()
    fixed = None if fixed_materials is None else np.asarray(fixed_materials, int)
    enc = QTTEncoder(problem.n_layers, 1 if fixed is not None else problem.K,
                     bits, problem.d_min, problem.d_max, order=order)
    seeds = (qwot_seeds(problem, enc, n_seed, rng=seed)
             if init == "qwot" and fixed is None else None)
    t0 = time.time()

    state = {"sweep": 0}

    def _polish(idx, val):
        """Short L-BFGS polish of the incumbent, re-encoded onto the lattice.

        Interleaving the gradient step with the sweeps, rather than running it
        once at the end, lets the cross keep searching around an already
        polished stack.
        """
        state["sweep"] += 1
        if not polish_every or state["sweep"] % polish_every:
            return None
        mm, d = enc.decode(idx)
        m_use = fixed if fixed is not None else mm[0]
        before = problem.counter.calls
        d2, f2, _ = refine_thickness(problem, m_use, d[0], max_iter=polish_iter,
                                     robust=robust)
        used = problem.counter.calls - before
        idx2 = enc.encode(mm, d2[None])[0]
        f_lat = float(_merit_fn(problem, enc, robust, fixed)(idx2[None])[0])
        used += 1
        return (idx2, f_lat, used) if f_lat < val else (idx, val, used)
    opt = TTOpt(_merit_fn(problem, enc, robust, fixed, penalty), enc, rank=rank, sweeps=sweeps,
                phi=phi, tau=tau, tau_end=tau_end, budget=budget, cons=cons,
                rng=seed, verbose=verbose, seeds=seeds,
                on_sweep=_polish if polish_every else None, **tt_extra)
    res = opt.optimize()
    m, d = enc.decode(res.idx)
    m = fixed if fixed is not None else m[0]
    d = d[0]
    calls, merits = res.curve()

    out = dict(encoder=enc, tt=res, mat=m, thick=d, merit=res.merit,
               calls=list(calls), curve=list(merits), lattice_merit=res.merit,
               n_calls_tt=res.n_calls, cache_hits=res.cache_hits)

    if refine:
        hist = []
        d2, f2, nc = refine_thickness(problem, m, d, history=hist, robust=robust)
        base = res.n_calls
        for c, v in hist:
            calls = np.append(calls, base + c)
            merits = np.append(merits, min(merits[-1], v))
        out.update(thick=d2, merit=float(min(f2, res.merit)),
                   calls=list(calls), curve=list(np.minimum.accumulate(merits)),
                   n_calls_refine=nc)
        if f2 > res.merit:  # refinement failed to help; keep the lattice point
            out["thick"] = d
            out["merit"] = res.merit

    out["wall_time_s"] = time.time() - t0
    out["report"] = problem.report(out["mat"], out["thick"])
    return out


def seed_study(problem, budget=20_000, seeds=(0, 1, 2, 3, 4),
               methods=("GA", "PSO", "CMA-ES", "Dual annealing",
                        "Multistart L-BFGS", "Random"),
               tt_kwargs=None, cons=None, verbose=True):
    """TT versus the baselines, equal TMM budget, several seeds."""
    tt_kwargs = dict(tt_kwargs or {})
    runs = {"TT (ours)": []}
    finals = {"TT (ours)": []}
    designs = {}

    for s in seeds:
        r = run_tt(problem, budget=budget, seed=s, cons=cons, **tt_kwargs)
        runs["TT (ours)"].append((np.asarray(r["calls"]), np.asarray(r["curve"])))
        finals["TT (ours)"].append(r["merit"])
        designs.setdefault("TT (ours)", r)
        if r["merit"] < designs["TT (ours)"]["merit"]:
            designs["TT (ours)"] = r
        if verbose:
            print(f"[TT ] seed {s}: merit={r['merit']:.5g} "
                  f"calls={problem.counter.calls}")

    for name in methods:
        runs[name], finals[name] = [], []
        for s in seeds:
            problem.counter.reset()
            res = BASELINES[name](problem, budget, rng=s)
            runs[name].append(res["history"])
            finals[name].append(res["merit"])
            best = designs.get(name)
            if best is None or res["merit"] < best["merit"]:
                designs[name] = dict(merit=res["merit"],
                                     mat=res["design"][0], thick=res["design"][1])
            if verbose:
                print(f"[{name:>18s}] seed {s}: merit={res['merit']:.5g}")
    return dict(runs=runs, finals=finals, designs=designs, budget=budget)


def ablation_grid(problem, param_grid, base=None, budget=8_000,
                  seeds=(0, 1, 2), verbose=False):
    """Cartesian ablation over TT hyper-parameters.

    `param_grid` maps a keyword of `run_tt` to a list of values.
    Returns a dict keyed by the value tuple, holding the merits per seed.
    """
    import itertools
    base = dict(base or {})
    keys = list(param_grid)
    out = {}
    for combo in itertools.product(*(param_grid[k] for k in keys)):
        kw = {**base, **dict(zip(keys, combo))}
        vals = []
        for s in seeds:
            r = run_tt(problem, budget=budget, seed=s, **kw)
            vals.append(r["merit"])
        out[combo] = np.asarray(vals)
        if verbose:
            print(dict(zip(keys, combo)), "->", np.median(vals))
    return out


def rank_study(problem, bits=3, n_layers=None, eps=1e-2, transform="exp",
               tau=1.0):
    """Full-tensor rank and entanglement analysis on a toy-sized problem."""
    n_layers = n_layers or problem.n_layers
    enc = QTTEncoder(n_layers, problem.K, bits, problem.d_min, problem.d_max,
                     order="layer")
    saved = problem.n_layers
    problem.n_layers = n_layers
    Y = full_merit_tensor(problem, enc, transform=transform, tau=tau)
    problem.n_layers = saved

    spec = cut_spectra(Y)
    S = entropy_profile(spec)
    r = effective_ranks(spec, eps)
    cuts = layer_cut_positions(enc)
    return dict(encoder=enc, tensor_shape=Y.shape, spectra=spec, entropy=S,
                eff_rank=r, layer_cuts=cuts,
                layer_entropy=S[cuts], layer_rank=r[cuts],
                max_rank=int(r.max()), mean_entropy=float(S.mean()))


def constraint_experiment(problem, budget=8_000, seeds=(0, 1, 2),
                          max_total_nm=None, no_repeat=True, bits=6,
                          mu=1.0, refine=False, **tt_kwargs):
    """Hard tensor constraint versus a soft penalty (contribution C2).

    Refinement is off by default: L-BFGS moves thicknesses off the lattice and
    would happily walk a feasible design back over the thickness budget, which
    would confound the thing being measured. Turn it on only with a projection
    step in place.
    """
    from .constraints import soft_penalty
    enc = QTTEncoder(problem.n_layers, problem.K, bits, problem.d_min,
                     problem.d_max, order="layer")
    cons = FeasibilityMPS(enc, no_repeat=no_repeat, max_total_nm=max_total_nm,
                          rates=problem.rates)

    rec = {}
    for label, use_cons in (("tensor constraint", True), ("soft penalty", False)):
        merits, feas = [], []
        for s in seeds:
            kw = dict(bits=bits, budget=budget, seed=s, refine=refine, **tt_kwargs)
            if use_cons:
                r = run_tt(problem, cons=cons, **kw)
            else:  # a real soft penalty, not an unconstrained run
                r = run_tt(problem, penalty=lambda M, T: soft_penalty(
                    problem, M, T, max_total_nm=max_total_nm,
                    no_repeat=no_repeat, mu=mu), **kw)
            ok = True
            if max_total_nm is not None:
                ok &= float(np.sum(r["thick"])) <= max_total_nm
            if no_repeat:
                ok &= bool(np.all(r["mat"][1:] != r["mat"][:-1]))
            merits.append(r["merit"])
            feas.append(float(ok))
        rec[label] = dict(merit=float(np.median(merits)),
                          feasible_frac=float(np.mean(feas)),
                          merits=merits)
    rec["_bond_dimensions"] = cons.bond_dimensions
    return rec


def monte_carlo_tolerance(problem, designs, sigma=2.0, n_mc=400, seed=0):
    """Merit distribution under Gaussian deposition errors."""
    rng = np.random.default_rng(seed)
    out = []
    for m, d in designs:
        M = np.repeat(np.asarray(m, int)[None], n_mc, axis=0)
        T = np.clip(np.asarray(d, float)[None] + rng.normal(0, sigma, (n_mc, len(d))),
                    0.0, None)
        out.append(problem.merit(M, T, count=False))
    return out


def summarise(problem, study):
    """Table rows for the manuscript: median, IQR and success rate."""
    rows = []
    thr = 1.2 * np.median(study["finals"]["TT (ours)"])
    for name, vals in study["finals"].items():
        v = np.asarray(vals, float)
        rows.append(dict(method=name, median=float(np.median(v)),
                         q1=float(np.percentile(v, 25)),
                         q3=float(np.percentile(v, 75)),
                         best=float(v.min()),
                         success_rate=float(np.mean(v <= thr)),
                         budget=study["budget"]))
    rows.sort(key=lambda r: r["median"])
    return rows


def run_tt_restart(problem, budget, seed=0, min_frac=0.95, **kw):
    """`run_tt` restarted with fresh seeds until the budget is spent.

    With a sharp transform the cross can collapse onto index sets it has
    already evaluated; every fibre then comes from the cache and the run stops
    early. Restarting keeps the evaluation budget comparable across methods.
    The returned curve is the best-so-far merit against cumulative calls.
    """
    used, k, best = 0, 0, None
    cc, cm = [], []
    while used < budget * min_frac:
        r = run_tt(problem, budget=budget - used, seed=1000 * seed + k, **kw)
        c = np.asarray(r["calls"], float) + used
        cc.extend(c.tolist())
        cm.extend(r["curve"])
        used += int(r["calls"][-1]) if len(r["calls"]) else 0
        k += 1
        if best is None or r["merit"] < best["merit"]:
            best = r
        if k > 50:
            break
    best = dict(best)
    best.update(calls=cc, curve=list(np.minimum.accumulate(cm)), total_calls=used,
                restarts=k)
    return best
