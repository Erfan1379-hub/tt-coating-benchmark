"""Yield-aware thickness design on a process-legal sequence (path B).

Stage 1 (cheap, done elsewhere): nominal enumeration picks the material
sequence. Stage 2 (this script): optimise the thicknesses for CVaR_0.9 of the
merit under Gaussian thickness error, where every evaluation costs n_mc TMMs.

Methods at an equal TMM budget, thicknesses only, sequence fixed:
  TT            tensor-train cross with restarts
  DA            scipy dual annealing
  CMA-ES        pycma, sigma0 = 20 nm
  NM-from-nom   Nelder-Mead started from the nominal optimum (the
                practitioner's route: design nominally, then robustify)
  nominal       the nominal optimum itself, no robust optimisation (cost 0)

The search uses common random numbers (one fixed error sample of size n_mc).
Every returned design is re-scored on an *independent* sample of 2000 error
draws, so no method is credited for over-fitting the search sample.

Usage: python tools/cvar_study.py <EB|MS> <seed_from> <seed_to> [budget]
One JSON per seed in results/cvar_<pal>/.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
from scipy.optimize import dual_annealing, minimize  # noqa: E402
import cma  # noqa: E402

import revision_runs as rr  # noqa: E402
from ttcoat.experiments import run_tt  # noqa: E402

pal = sys.argv[1]
s0, s1 = int(sys.argv[2]), int(sys.argv[3])
BUD = int(sys.argv[4]) if len(sys.argv) > 4 else 320_000
N_MC, SIG, ALPHA = 32, 2.0, 0.9
LO, HI = rr.D_MIN, rr.D_MAX
outdir = os.path.join(rr.OUT, f"cvar_{pal}")
os.makedirs(outdir, exist_ok=True)

p = rr.problem(pal)
# fixed sequence: best 8-layer nominal design found by any method
cands = [json.load(open(f"{rr.OUT}/refplus_{pal}.json"))["best"],
         json.load(open(f"{rr.OUT}/ref_{pal}.json"))["best"],
         json.load(open(f"{rr.OUT}/needle_{pal}.json"))["best"]]
cands += json.load(open(f"{rr.OUT}/tt_{pal}.json"))["runs"]
cands = [c for c in cands if len(c["materials"]) == 8]
nom = min(cands, key=lambda c: c["merit"])
m = np.array([p.palette.index(s) for s in nom["materials"]])
d_nom = np.clip(np.array(nom["thick"]), LO, HI)
N = len(m)
p.n_layers = N
robust = dict(sigma=SIG, n_mc=N_MC, alpha=ALPHA, rng=12345)

rng_test = np.random.default_rng(987654)
E_test = rng_test.normal(0.0, SIG, (2000, N))


def test_score(d):
    """Out-of-sample CVaR, median merit, and R_mean percentiles (2000 draws)."""
    T = np.clip(np.asarray(d)[None] + E_test, 0.0, None)
    R = p.spectra(np.repeat(m[None], len(T), 0), T, count=False)
    f = p.merit_from_R(R)
    fs = np.sort(f)
    k = int(np.ceil((1 - ALPHA) * len(fs)))
    Rm = 100 * np.sum(p.w_spec[None] * R[:, :, 0], axis=1)
    return dict(cvar_test=float(fs[-k:].mean()), merit_median=float(np.median(f)),
                R_p50=float(np.median(Rm)), R_p90=float(np.percentile(Rm, 90)),
                R_p99=float(np.percentile(Rm, 99)),
                yield_R_below_0p5=float(np.mean(Rm < 0.5)),
                yield_R_below_1p0=float(np.mean(Rm < 1.0)))


class Tracker:
    def __init__(self):
        p.counter.reset()
        self.best, self.x = np.inf, None
        self.c, self.v = [], []

    def f(self, x):
        x = np.clip(np.asarray(x, float), LO, HI)
        if p.counter.calls >= BUD:
            return self.best + 1.0  # budget spent: flat, forces termination
        v = float(p.cvar_merit(m[None], x[None], **robust)[0])
        if v < self.best:
            self.best, self.x = v, x.copy()
        self.c.append(p.counter.calls)
        self.v.append(self.best)
        return v


def thin(c, v, n=200):
    c, v = np.asarray(c), np.asarray(v)
    if len(c) <= n:
        return c.tolist(), v.tolist()
    i = np.unique(np.linspace(0, len(c) - 1, n).astype(int))
    return c[i].tolist(), v[i].tolist()


nominal_rec = dict(thick=d_nom.tolist(),
                   cvar_search=float(p.cvar_merit(m[None], d_nom[None], **robust)[0]),
                   **test_score(d_nom))

for seed in range(s0, s1):
    path = os.path.join(outdir, f"seed{seed:02d}.json")
    if os.path.exists(path):
        continue
    rec = dict(seed=seed, budget_tmm=BUD, sequence=nom["materials"],
               nominal_R_mean=nom["R_mean_%"], nominal=nominal_rec, methods={})

    t = time.time()
    # TTOpt counts *designs*; one robust design costs N_MC TMMs. Budget and
    # curve are converted to TMMs here, measured by the problem's own counter.
    used, k, best_r, cc, cv_ = 0, 0, None, [], []
    while used < BUD * 0.95 and k < 50:
        rem = (BUD - used) // N_MC
        if rem < 50:
            break
        r_ = run_tt(p, budget=rem, seed=1000 * seed + k, bits=7, rank=4, sweeps=60,
                    tau=1.5, tau_end=0.10, fixed_materials=m, robust=robust, refine=False)
        tmm = int(p.counter.calls)  # run_tt resets the counter at its start
        cc += (np.asarray(r_["calls"], float) * N_MC + used).tolist()
        cv_ += list(r_["curve"])
        used += tmm
        k += 1
        if best_r is None or r_["merit"] < best_r["merit"]:
            best_r = r_
    r = dict(merit=best_r["merit"], thick=best_r["thick"], calls=cc,
             curve=list(np.minimum.accumulate(cv_)), total_calls=used, restarts=k)
    c, v = thin(r["calls"], r["curve"])
    rec["methods"]["TT"] = dict(cvar_search=float(r["merit"]), calls=int(r["total_calls"]),
                                restarts=int(r["restarts"]), wall_s=time.time() - t,
                                thick=list(map(float, r["thick"])), curve_c=c, curve_v=v,
                                **test_score(r["thick"]))

    t = time.time(); tr = Tracker()
    dual_annealing(tr.f, bounds=[(LO, HI)] * N, maxfun=BUD // N_MC, seed=seed)
    c, v = thin(tr.c, tr.v)
    rec["methods"]["DA"] = dict(cvar_search=tr.best, calls=int(p.counter.calls),
                                wall_s=time.time() - t, thick=tr.x.tolist(),
                                curve_c=c, curve_v=v, **test_score(tr.x))

    t = time.time(); tr = Tracker()
    rs = np.random.default_rng(seed)
    x0 = rs.uniform(LO, 200.0, N)
    es = cma.CMAEvolutionStrategy(x0, 20.0, dict(bounds=[LO, HI], seed=seed + 1,
                                                 verbose=-9, maxfevals=BUD // N_MC))
    while not es.stop() and p.counter.calls < BUD:
        X = es.ask()
        es.tell(X, [tr.f(x) for x in X])
        if es.stop() and p.counter.calls < BUD * 0.9:  # IPOP-style restart
            es = cma.CMAEvolutionStrategy(rs.uniform(LO, 200.0, N), 20.0,
                                          dict(bounds=[LO, HI], seed=int(rs.integers(1e6)),
                                               verbose=-9, popsize=es.popsize * 2))
    c, v = thin(tr.c, tr.v)
    rec["methods"]["CMA-ES"] = dict(cvar_search=tr.best, calls=int(p.counter.calls),
                                    wall_s=time.time() - t, thick=tr.x.tolist(),
                                    curve_c=c, curve_v=v, **test_score(tr.x))

    # practitioner route: start from the nominal optimum, derivative-free polish
    t = time.time(); tr = Tracker()
    x = d_nom.copy()
    while p.counter.calls < BUD * 0.95:
        res = minimize(tr.f, x, method="Nelder-Mead",
                       options=dict(maxfev=BUD // N_MC, xatol=1e-3, fatol=1e-9,
                                    initial_simplex=None if len(tr.c) == 0 else
                                    np.vstack([tr.x] + [tr.x + np.eye(N)[i] * 5.0
                                                        for i in range(N)])))
        if tr.x is None or np.allclose(res.x, x, atol=1e-3):
            break
        x = tr.x.copy()
    c, v = thin(tr.c, tr.v)
    rec["methods"]["NM-from-nominal"] = dict(cvar_search=tr.best, calls=int(p.counter.calls),
                                             wall_s=time.time() - t, thick=tr.x.tolist(),
                                             curve_c=c, curve_v=v, **test_score(tr.x))

    json.dump(rec, open(path, "w"), default=float)
    print(pal, seed, {k: (round(v["cvar_search"], 5), round(v["cvar_test"], 5), v["calls"])
                      for k, v in rec["methods"].items()},
          "nominal", round(nominal_rec["cvar_test"], 5), flush=True)
