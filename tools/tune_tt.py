import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import revision_runs as rr
from ttcoat.encoding import QTTEncoder
from ttcoat.constraints_matset import MaterialSetMPS
from ttcoat.experiments import run_tt
pal = sys.argv[1]; seeds = int(sys.argv[2])
p = rr.problem(pal); cap = rr.cap_index(p, pal)
variants = {
 "base_s14":   dict(bits=7, rank=4, sweeps=14),
 "base_s60":   dict(bits=7, rank=4, sweeps=60),
 "qwot_s60":   dict(bits=7, rank=4, sweeps=60, init="qwot", n_seed=16),
 "polish_s60": dict(bits=7, rank=4, sweeps=60, polish_every=3),
 "r8_s60":     dict(bits=7, rank=8, sweeps=60),
 "hot_s60":    dict(bits=7, rank=4, sweeps=60, tau=4.0, tau_end=0.05),
 "polr8":      dict(bits=7, rank=8, sweeps=60, polish_every=3),
}
if len(sys.argv) > 3: variants = {k: variants[k] for k in sys.argv[3].split(",")}
out = {}
for name, kw in variants.items():
    enc = QTTEncoder(p.n_layers, p.K, kw["bits"], p.d_min, p.d_max)
    cons = MaterialSetMPS(enc, 2, True, cap)
    res = []
    for s in range(seeds):
        t = time.time()
        kk=dict(tau=1.5, tau_end=0.10); kk.update(kw)
        r = run_tt(p, budget=40000, seed=s, cons=cons, **kk)
        d = rr.describe(p, r["mat"], r["thick"])
        res.append((r["merit"], r["calls"][-1], time.time() - t, "/".join(sorted(set(d["materials"])))))
    m = [x[0] for x in res]
    out[name] = res
    print(f"{name:12s} median={np.median(m):.5f} min={min(m):.5f} calls~{np.median([x[1] for x in res]):.0f} t~{np.median([x[2] for x in res]):.1f}s pairs={[x[3] for x in res]}", flush=True)
json.dump(out, open(os.path.join(rr.OUT, f"tune_{pal}.json"), "w"), default=float)
