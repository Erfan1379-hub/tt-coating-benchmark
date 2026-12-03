"""Experiments added for the Scientific Reports revision.

  ref      exhaustive reference: every admissible material sequence (at most
           two materials, no repeats, optional cap) with 4..8 layers, each
           thickness-optimised by multistart L-BFGS-B. This is the best design
           the process rules allow, up to local-search noise.
  tt       tensor method with the material-set automaton, 20 seeds.
  needle   needle + thickness-scanned starts, once per material pair.
  pen      feasibility tensor vs a *real* soft penalty (three weights) vs
           unconstrained, 20 seeds.
  cvar     yield-aware design where each merit evaluation costs n_mc TMMs:
           tensor vs needle at equal TMM budget, and Monte-Carlo tolerance of
           nominal vs robust designs.

Usage: python tools/revision_runs.py <exp> <palette EB|MS> [--seeds N]
Results go to results/<exp>_<palette>.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ttcoat import films  # noqa: E402
from ttcoat.constraints import FeasibilityMPS, soft_penalty  # noqa: E402
from ttcoat.constraints_matset import MaterialSetMPS  # noqa: E402
from ttcoat.encoding import QTTEncoder  # noqa: E402
from ttcoat.experiments import run_tt  # noqa: E402
from ttcoat.merit import CoatingProblem  # noqa: E402
from ttcoat import needle as nd  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)

WL = np.linspace(400.0, 800.0, 41)
N_LAYERS = 8
D_MIN, D_MAX = 10.0, 250.0


def problem(pal_key, n_layers=N_LAYERS):
    spec = films.PALETTES[pal_key]
    return CoatingProblem(name=pal_key, palette=spec["palette"], n_layers=n_layers,
                          wl=WL, d_min=D_MIN, d_max=D_MAX, substrate="BK7")


def cap_index(p, pal_key):
    cap = films.PALETTES[pal_key]["cap"]
    return None if cap is None else p.palette.index(cap)


def pairs(p, cap):
    core = [k for k in range(p.K) if k != cap]
    return list(itertools.combinations(core, 2))


def describe(p, m, d):
    rep = p.report(m, d)
    return dict(materials=[p.palette[i] for i in m], thick=[float(x) for x in d],
                **{k: float(v) for k, v in rep.items()})


def dump(name, obj):
    path = os.path.join(OUT, name + ".json")
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    print("wrote", path, flush=True)


# ---------------------------------------------------------------- reference
def exp_ref(pal_key, n_starts=16, seed=0):
    p = problem(pal_key)
    cap = cap_index(p, pal_key)
    rng = np.random.default_rng(seed)
    seqs = []
    for a, b in pairs(p, cap):
        for N in range(4, N_LAYERS + 1):
            for first, second in ((a, b), (b, a)):
                for use_cap in ((False, True) if cap is not None else (False,)):
                    body = N - 1 if use_cap else N
                    m = [first if i % 2 == 0 else second for i in range(body)]
                    if use_cap:
                        m = [cap] + m
                    seqs.append(m)
    t0 = time.time()
    p.counter.reset()
    rows = []
    for m in seqs:
        best = (np.inf, None)
        for s in range(n_starts):
            x0 = rng.uniform(D_MIN, 180.0, len(m))
            x, f = nd._refine(p, m, x0, D_MIN, D_MAX, max_iter=150)
            if f < best[0]:
                best = (f, x)
        rows.append(dict(seq=[p.palette[i] for i in m], N=len(m),
                         merit=float(best[0]), thick=[float(v) for v in best[1]]))
    rows.sort(key=lambda r: r["merit"])
    b = rows[0]
    mi = [p.palette.index(s) for s in b["seq"]]
    # best per layer count and per pair, for the paper
    by_N = {}
    for r in rows:
        by_N.setdefault(r["N"], r)
    by_pair = {}
    for r in rows:
        key = "/".join(sorted(set(s for s in r["seq"] if s != films.PALETTES[pal_key]["cap"])))
        if r["N"] == N_LAYERS or key not in by_pair:
            if key not in by_pair or r["merit"] < by_pair[key]["merit"]:
                by_pair[key] = r
    dump(f"ref_{pal_key}", dict(
        n_sequences=len(seqs), n_starts=n_starts, tmm_evals=p.counter.calls,
        wall_s=time.time() - t0, best=describe(p, mi, b["thick"]),
        best_by_N={int(k): v for k, v in by_N.items()},
        best_by_pair={k: dict(merit=v["merit"], N=v["N"], seq=v["seq"])
                      for k, v in by_pair.items()},
        top10=rows[:10]))


# ---------------------------------------------------------------- tensor
def exp_tt(pal_key, seeds=20, budget=40_000, bits=7, rank=4, sweeps=60):
    p = problem(pal_key)
    cap = cap_index(p, pal_key)
    enc = QTTEncoder(p.n_layers, p.K, bits, p.d_min, p.d_max, order="layer")
    cons = MaterialSetMPS(enc, max_materials=2, no_repeat=True, cap_idx=cap)
    runs = []
    for s in range(seeds):
        t0 = time.time()
        # restart with a fresh seed whenever the cross collapses before the
        # budget is spent (all fibres cached), so every run uses its budget
        used, k, r = 0, 0, None
        while used < budget * 0.95:
            ri = run_tt(p, bits=bits, rank=rank, sweeps=sweeps, budget=budget - used,
                        tau=1.5, tau_end=0.10, seed=1000 * s + k, cons=cons, refine=True)
            used += int(ri["calls"][-1])
            k += 1
            if r is None or ri["merit"] < r["merit"]:
                r = ri
        r["calls"] = [used]
        ok = cons.feasible_design(r["mat"])
        runs.append(dict(seed=s, feasible=bool(ok), restarts=k,
                         calls=int(r["calls"][-1]), wall_s=time.time() - t0,
                         curve_calls=[int(c) for c in r["calls"]],
                         curve=[float(v) for v in r["curve"]],
                         **describe(p, r["mat"], r["thick"])))
        print(f"[TT {pal_key}] seed {s}: merit={r['merit']:.5f} "
              f"R={runs[-1]['R_mean_%']:.3f}% {runs[-1]['materials']} "
              f"feas={ok} t={runs[-1]['wall_s']:.1f}s", flush=True)
    m = np.array([r["merit"] for r in runs])
    dump(f"tt_{pal_key}", dict(budget=budget, bits=bits, rank=rank, sweeps=sweeps,
                               automaton=cons.bond_dimensions,
                               median=float(np.median(m)),
                               q25=float(np.percentile(m, 25)),
                               q75=float(np.percentile(m, 75)),
                               feasible_frac=float(np.mean([r["feasible"] for r in runs])),
                               runs=runs))


# ---------------------------------------------------------------- needle
def exp_needle(pal_key, budget_per_pair=40_000):
    p = problem(pal_key)
    cap = cap_index(p, pal_key)
    t0 = time.time()
    p.counter.reset()
    best, res, total = nd.needle_all_pairs(
        p, pairs(p, cap), cap=cap, n_max=N_LAYERS, d_min=D_MIN,
        budget=budget_per_pair)
    per_pair = []
    for r in res:
        if r["mat"] is None:
            continue
        per_pair.append(dict(pair=[p.palette[i] for i in r["pair"]],
                             calls=int(r["calls"]),
                             curve_calls=[int(c) for c in r["curve"][0]],
                             curve=[float(v) for v in r["curve"][1]],
                             **describe(p, r["mat"], r["thick"])))
        print(f"[needle {pal_key}] {per_pair[-1]['pair']}: "
              f"merit={r['merit']:.5f} R={per_pair[-1]['R_mean_%']:.3f}% "
              f"N={len(r['mat'])} calls={r['calls']}", flush=True)
    per_pair.sort(key=lambda r: r["merit"])
    dump(f"needle_{pal_key}", dict(budget_per_pair=budget_per_pair,
                                   total_calls=int(total), wall_s=time.time() - t0,
                                   best=per_pair[0], per_pair=per_pair))


# ---------------------------------------------------------------- penalty
def exp_pen(pal_key, seeds=20, budget=8_000, t_max=450.0, bits=6,
            mus=(0.1, 1.0, 10.0)):
    """Hard feasibility tensor vs soft penalty, now with a real penalty."""
    p = problem(pal_key)
    enc = QTTEncoder(p.n_layers, p.K, bits, p.d_min, p.d_max, order="layer")
    cons = FeasibilityMPS(enc, no_repeat=True, max_total_nm=t_max)

    def feasible(m, d):
        return bool(np.sum(d) <= t_max + 1e-9 and np.all(m[1:] != m[:-1]))

    arms = [("tensor", None)] + [(f"penalty mu={mu:g}", mu) for mu in mus] + \
           [("unconstrained", "none")]
    rec = {}
    for label, mu in arms:
        merits, feas, merits_feas = [], [], []
        for s in range(seeds):
            kw = dict(bits=bits, budget=budget, seed=s, refine=False,
                      tau=1.5, tau_end=0.10, rank=4, sweeps=14)
            if label == "tensor":
                r = run_tt(p, cons=cons, **kw)
            elif mu == "none":
                r = run_tt(p, **kw)
            else:
                r = run_tt(p, penalty=lambda M, T, mu=mu: soft_penalty(
                    p, M, T, max_total_nm=t_max, no_repeat=True, mu=mu), **kw)
            m, d = r["mat"], r["thick"]
            f = float(p.merit(m[None], d[None], count=False)[0])  # merit without penalty
            ok = feasible(m, d)
            merits.append(f)
            feas.append(ok)
            if ok:
                merits_feas.append(f)
        rec[label] = dict(median_merit=float(np.median(merits)),
                          feasible_frac=float(np.mean(feas)),
                          median_merit_feasible=(float(np.median(merits_feas))
                                                 if merits_feas else None),
                          merits=merits, feasible=feas)
        print(f"[pen {pal_key}] {label}: feas={np.mean(feas):.2f} "
              f"median={np.median(merits):.5f}", flush=True)
    rec["_bond"] = dict(no_repeat=cons.K, thickness_budget=cons.nb_t,
                        state_space=cons.n_states, resolution_nm=enc.resolution_nm)
    dump(f"pen_{pal_key}", rec)


# ---------------------------------------------------------------- CVaR
def exp_cvar(pal_key, seeds=10, tmm_budget=320_000, n_mc=32, sigma=2.0):
    p = problem(pal_key)
    cap = cap_index(p, pal_key)
    robust = dict(sigma=sigma, n_mc=n_mc, alpha=0.9, rng=12345)
    bits = 7
    enc = QTTEncoder(p.n_layers, p.K, bits, p.d_min, p.d_max, order="layer")
    cons = MaterialSetMPS(enc, max_materials=2, no_repeat=True, cap_idx=cap)
    out = dict(n_mc=n_mc, sigma_nm=sigma, alpha=0.9, tmm_budget=tmm_budget)

    tt_runs = []
    for s in range(seeds):
        t0 = time.time()
        r = run_tt(p, bits=bits, rank=4, sweeps=14, budget=tmm_budget, tau=1.5,
                   tau_end=0.10, seed=s, cons=cons, refine=True, robust=robust)
        cv = float(p.cvar_merit(r["mat"][None], r["thick"][None], **robust)[0])
        tt_runs.append(dict(seed=s, cvar=cv, calls=int(r["calls"][-1]),
                            wall_s=time.time() - t0, **describe(p, r["mat"], r["thick"])))
        print(f"[cvar TT {pal_key}] seed {s}: cvar={cv:.5f} calls={r['calls'][-1]} "
              f"{tt_runs[-1]['materials']}", flush=True)
    out["tt"] = tt_runs

    # needle with the robust merit, all pairs, the same total TMM budget
    p.counter.reset()
    best, res, total = nd.needle_all_pairs(
        p, pairs(p, cap), cap=cap, n_max=N_LAYERS, d_min=D_MIN,
        budget=tmm_budget // len(pairs(p, cap)), robust=robust,
        t_starts=(250, 400))
    cv = float(p.cvar_merit(best["mat"][None], best["thick"][None], **robust)[0])
    out["needle"] = dict(cvar=cv, calls=int(total), pair=[p.palette[i] for i in best["pair"]],
                         **describe(p, best["mat"], best["thick"]))
    print(f"[cvar needle {pal_key}] cvar={cv:.5f} calls={total}", flush=True)
    dump(f"cvar_{pal_key}", out)


def exp_mc(pal_key, n_mc=400, sigma=2.0):
    """Monte-Carlo tolerance: nominal reference design vs best CVaR design."""
    p = problem(pal_key)
    ref = json.load(open(os.path.join(OUT, f"ref_{pal_key}.json")))["best"]
    cv = json.load(open(os.path.join(OUT, f"cvar_{pal_key}.json")))
    rob = min(cv["tt"], key=lambda r: r["cvar"])
    rng = np.random.default_rng(7)
    out = {}
    E = rng.normal(0, sigma, (n_mc, N_LAYERS))
    for label, des in (("nominal optimum", ref), ("CVaR (tensor)", rob),
                       ("CVaR (needle)", cv["needle"])):
        m = np.array([p.palette.index(s) for s in des["materials"]])
        d = np.array(des["thick"])
        T = np.clip(d[None] + E[:, :len(d)], 0, None)
        R = p.spectra(np.repeat(m[None], n_mc, 0), T, count=False)
        Rm = 100 * np.sum(p.w_spec[None, :] * R[:, :, 0], axis=1)
        out[label] = dict(nominal_R_mean_pct=des["R_mean_%"],
                          p10=float(np.percentile(Rm, 10)), p50=float(np.median(Rm)),
                          p90=float(np.percentile(Rm, 90)), p99=float(np.percentile(Rm, 99)),
                          yield_below_0p5pct=float(np.mean(Rm < 0.5)),
                          materials=des["materials"], thick=des["thick"])
        print(label, out[label], flush=True)
    dump(f"mc_{pal_key}", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("pal")
    ap.add_argument("--seeds", type=int, default=None)
    a = ap.parse_args()
    fn = globals()["exp_" + a.exp]
    kw = {} if a.seeds is None else dict(seeds=a.seeds)
    fn(a.pal, **kw)
