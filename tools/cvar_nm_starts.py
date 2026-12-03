"""Nelder-Mead CVaR polish from starting designs of different provenance,
with the cost of obtaining the start counted inside the same 3.2e5-TMM budget.

Start types (sequence fixed to the best 8-layer design's sequence):
  rand      uniform random start in [10,200] nm, no nominal optimisation
  lb1       1 random L-BFGS-B start on the nominal merit (cost counted)
  lb16      best of 16 random L-BFGS-B starts (cost counted)
  lb64      best of 64 random L-BFGS-B starts (cost counted)
Per seed the random starts differ. Same NM loop, clipping and test sample as
tools/cvar_study.py. Usage: python tools/cvar_nm_starts.py <EB|MS> s0 s1
Output: results/rev2/nmstarts_<pal>/seedXX.json (resumable)."""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from scipy.optimize import minimize
import revision_runs as rr
from ttcoat import needle as nd

pal = sys.argv[1]; s0, s1 = int(sys.argv[2]), int(sys.argv[3])
BUD = 320_000; N_MC, SIG, ALPHA = 32, 2.0, 0.9; LO, HI = rr.D_MIN, rr.D_MAX
outdir = os.path.join(rr.OUT, "rev2", f"nmstarts_{pal}"); os.makedirs(outdir, exist_ok=True)
p = rr.problem(pal)
ref = json.load(open(f"{rr.OUT}/cvar_{pal}/seed00.json"))
m = np.array([p.palette.index(s) for s in ref["sequence"]]); N = len(m); p.n_layers = N
robust = dict(sigma=SIG, n_mc=N_MC, alpha=ALPHA, rng=12345)
E_test = np.random.default_rng(987654).normal(0.0, SIG, (2000, N))

def test_score(d):
    T = np.clip(np.asarray(d)[None] + E_test, 0.0, None)
    R = p.spectra(np.repeat(m[None], len(T), 0), T, count=False)
    f = np.sort(p.merit_from_R(R)); k = int(np.ceil((1 - ALPHA) * len(f)))
    Rm = 100 * np.sum(p.w_spec[None] * R[:, :, 0], axis=1)
    return dict(cvar_test=float(f[-k:].mean()), R_p50=float(np.median(Rm)),
                R_p90=float(np.percentile(Rm, 90)), yield_R_below_0p5=float(np.mean(Rm < 0.5)))

def nominal_merit(x):
    return float(p.merit(m[None], np.clip(x, LO, HI)[None], count=False)[0])

def nm_polish(x0, budget):
    p.counter.reset(); best = [np.inf, None]
    def f(x):
        x = np.clip(np.asarray(x, float), LO, HI)
        if p.counter.calls >= budget: return best[0] + 1.0
        v = float(p.cvar_merit(m[None], x[None], **robust)[0])
        if v < best[0]: best[0], best[1] = v, x.copy()
        return v
    x, first = x0.copy(), True
    while p.counter.calls < budget * 0.95:
        simplex = None if first else np.vstack([best[1]] + [best[1] + np.eye(N)[i] * 5.0 for i in range(N)])
        res = minimize(f, x, method="Nelder-Mead",
                       options=dict(maxfev=budget // N_MC, xatol=1e-3, fatol=1e-9, initial_simplex=simplex))
        first = False
        if best[1] is None or np.allclose(res.x, x, atol=1e-3): break
        x = best[1].copy()
    return best[1], best[0], int(p.counter.calls)

for seed in range(s0, s1):
    path = os.path.join(outdir, f"seed{seed:02d}.json")
    if os.path.exists(path): continue
    rng = np.random.default_rng(5000 + seed); rec = dict(seed=seed, pal=pal, starts={}); t0 = time.time()
    for name, ns in (("rand", 0), ("lb1", 1), ("lb16", 16), ("lb64", 64)):
        p.counter.reset(); c0 = 0
        if ns == 0:
            x0 = rng.uniform(LO, 200.0, N); nom = None; start_cost = 0
        else:
            best = (np.inf, None)
            for _ in range(ns):
                x, v = nd._refine(p, list(m), rng.uniform(LO, 180.0, N), LO, HI, max_iter=150)
                if v < best[0]: best = (v, x)
            x0, nom, start_cost = np.clip(best[1], LO, HI), float(best[0]), int(p.counter.calls)
        x, fs, used = nm_polish(x0, max(BUD - start_cost, 20_000))
        rec["starts"][name] = dict(start_cost_tmm=start_cost, nm_cost_tmm=used, total_tmm=start_cost + used,
                                   start_nominal_merit=nom, start_Rmean=None,
                                   start_cvar_test=test_score(x0)["cvar_test"], cvar_search=float(fs),
                                   thick=x.tolist(), **test_score(x))
    json.dump(rec, open(path, "w"), default=float)
    print(pal, seed, {k: (v["total_tmm"], round(v["cvar_test"], 5)) for k, v in rec["starts"].items()},
          "%.0fs" % (time.time() - t0), flush=True)
