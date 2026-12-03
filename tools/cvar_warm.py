"""Warm-started global/local optimizers for the CVaR study (fairness check).
CMA-ES (sigma0 = 5 nm) and dual annealing (x0 = nominal optimum) are started
from the SAME nominal optimum that Nelder-Mead uses, with the same 3.2e5-TMM cap
and the same bounds, clipping and 2000-draw test sample as cvar_study.py.
Usage: python tools/cvar_warm.py <EB|MS> s0 s1 -> results/rev2/warm_<pal>/seedXX.json"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, cma
from scipy.optimize import dual_annealing
import revision_runs as rr

pal = sys.argv[1]; s0, s1 = int(sys.argv[2]), int(sys.argv[3])
BUD = 320_000; N_MC, SIG, ALPHA = 32, 2.0, 0.9; LO, HI = rr.D_MIN, rr.D_MAX
outdir = os.path.join(rr.OUT, "rev2", f"warm_{pal}"); os.makedirs(outdir, exist_ok=True)
p = rr.problem(pal)
ref = json.load(open(f"{rr.OUT}/cvar_{pal}/seed00.json"))
m = np.array([p.palette.index(s) for s in ref["sequence"]]); N = len(m); p.n_layers = N
d_nom = np.clip(np.array(ref["nominal"]["thick"]), LO, HI)
robust = dict(sigma=SIG, n_mc=N_MC, alpha=ALPHA, rng=12345)
E_test = np.random.default_rng(987654).normal(0.0, SIG, (2000, N))

def test_score(d):
    T = np.clip(np.asarray(d)[None] + E_test, 0.0, None)
    R = p.spectra(np.repeat(m[None], len(T), 0), T, count=False)
    f = np.sort(p.merit_from_R(R)); k = int(np.ceil((1 - ALPHA) * len(f)))
    Rm = 100 * np.sum(p.w_spec[None] * R[:, :, 0], axis=1)
    return dict(cvar_test=float(f[-k:].mean()), R_p50=float(np.median(Rm)),
                R_p90=float(np.percentile(Rm, 90)), yield_R_below_0p5=float(np.mean(Rm < 0.5)))

class Tracker:
    def __init__(self): p.counter.reset(); self.best, self.x = np.inf, None
    def f(self, x):
        x = np.clip(np.asarray(x, float), LO, HI)
        if p.counter.calls >= BUD: return self.best + 1.0
        v = float(p.cvar_merit(m[None], x[None], **robust)[0])
        if v < self.best: self.best, self.x = v, x.copy()
        return v

for seed in range(s0, s1):
    path = os.path.join(outdir, f"seed{seed:02d}.json")
    if os.path.exists(path): continue
    rec = dict(seed=seed, pal=pal, methods={}); t0 = time.time()
    tr = Tracker()
    es = cma.CMAEvolutionStrategy(d_nom.copy(), 5.0, dict(bounds=[LO, HI], seed=seed + 1, verbose=-9,
                                                          maxfevals=BUD // N_MC))
    while not es.stop() and p.counter.calls < BUD:
        X = es.ask(); es.tell(X, [tr.f(x) for x in X])
    rec["methods"]["CMA-ES warm (sigma0=5nm)"] = dict(cvar_search=tr.best, calls=int(p.counter.calls),
                                                       thick=tr.x.tolist(), **test_score(tr.x))
    tr = Tracker()
    dual_annealing(tr.f, bounds=[(LO, HI)] * N, x0=d_nom.copy(), maxfun=BUD // N_MC, seed=seed)
    rec["methods"]["DA warm (x0=nominal)"] = dict(cvar_search=tr.best, calls=int(p.counter.calls),
                                                  thick=tr.x.tolist(), **test_score(tr.x))
    json.dump(rec, open(path, "w"), default=float)
    print(pal, seed, {k: round(v["cvar_test"], 5) for k, v in rec["methods"].items()}, "%.0fs" % (time.time() - t0), flush=True)
