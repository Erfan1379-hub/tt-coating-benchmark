"""CVaR thickness design on a fixed, process-legal sequence: the one regime left
where evaluation count could matter. TT (thickness only) vs multistart L-BFGS
vs dual annealing, equal TMM budget (each CVaR evaluation = n_mc TMMs)."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, revision_runs as rr
from scipy.optimize import dual_annealing
from ttcoat import needle as nd
from ttcoat.experiments import run_tt
pal = sys.argv[1]; seeds = int(sys.argv[2]); BUD = int(sys.argv[3]) if len(sys.argv) > 3 else 320_000
p = rr.problem(pal)
cands = [json.load(open(f"{rr.OUT}/refplus_{pal}.json"))["best"],
         json.load(open(f"{rr.OUT}/ref_{pal}.json"))["best"]]
cands += json.load(open(f"{rr.OUT}/tt_{pal}.json"))["runs"]
cands += [json.load(open(f"{rr.OUT}/needle_{pal}.json"))["best"]]
# the fixed sequence is the best 8-layer design found by any method
cands = [c for c in cands if len(c["materials"]) == 8]
refp = min(cands, key=lambda c: c["merit"])
print("sequence", refp["materials"], refp["R_mean_%"], flush=True)
m = np.array([p.palette.index(s) for s in refp["materials"]]); N = len(m)
p.n_layers = N
robust = dict(sigma=2.0, n_mc=32, alpha=0.9, rng=12345)
def cv(x): return float(p.cvar_merit(m[None], np.asarray(x)[None], **robust)[0])
res = {"TT": [], "Multistart L-BFGS": [], "Dual annealing": []}
for s in range(seeds):
    # TT
    t = time.time()
    r = run_tt(p, bits=7, rank=4, sweeps=60, budget=BUD, tau=1.5, tau_end=0.1, seed=s,
               fixed_materials=m, robust=robust, refine=True)
    res["TT"].append(dict(cvar=cv(r["thick"]), calls=int(r["calls"][-1]), t=time.time() - t, thick=list(map(float, r["thick"]))))
    # multistart L-BFGS
    rng = np.random.default_rng(s); p.counter.reset(); best = (np.inf, None); t = time.time()
    while p.counter.calls < BUD:
        x, v = nd._refine(p, m, rng.uniform(10, 200, N), 10, 250, max_iter=60, robust=robust)
        if v < best[0]: best = (v, x)
    res["Multistart L-BFGS"].append(dict(cvar=cv(best[1]), calls=int(p.counter.calls), t=time.time() - t, thick=list(map(float, best[1]))))
    # dual annealing
    p.counter.reset(); t = time.time()
    rr_ = dual_annealing(lambda x: cv(x), bounds=[(10, 250)] * N, maxfun=BUD // 32, seed=s)
    res["Dual annealing"].append(dict(cvar=cv(rr_.x), calls=int(p.counter.calls), t=time.time() - t, thick=list(map(float, rr_.x))))
    print(s, {k: round(v[-1]["cvar"], 5) for k, v in res.items()}, {k: v[-1]["calls"] for k, v in res.items()}, flush=True)
out = dict(sequence=refp["materials"], budget_tmm=BUD, robust=robust,
           summary={k: dict(median=float(np.median([x["cvar"] for x in v])), best=float(min(x["cvar"] for x in v))) for k, v in res.items()}, runs=res)
rr.dump(f"cvarfixed_{pal}", out); print(out["summary"])
