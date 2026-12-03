import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, revision_runs as rr
from ttcoat import needle as nd, films
pal = sys.argv[1]; p = rr.problem(pal); cap = rr.cap_index(p, pal)
ref = json.load(open(f"{rr.OUT}/ref_{pal}.json"))
capn = films.PALETTES[pal]["cap"]
top = sorted(ref["best_by_pair"].items(), key=lambda kv: kv[1]["merit"])[:3]
rng = np.random.default_rng(1); p.counter.reset(); t0 = time.time()
rows = []
for key, _ in top:
    a, b = [p.palette.index(x) for x in key.split("/")]
    for N in (7, 8):
        for f, s in ((a, b), (b, a)):
            for uc in ((False, True) if cap is not None else (False,)):
                body = N - 1 if uc else N
                m = ([cap] if uc else []) + [f if i % 2 == 0 else s for i in range(body)]
                best = (np.inf, None)
                for _ in range(64):
                    x, v = nd._refine(p, m, rng.uniform(10, 200, len(m)), 10, 250, max_iter=200)
                    if v < best[0]: best = (v, x)
                rows.append(dict(seq=[p.palette[i] for i in m], merit=float(best[0]), thick=[float(v) for v in best[1]]))
rows.sort(key=lambda r: r["merit"])
b = rows[0]; mi = [p.palette.index(x) for x in b["seq"]]
out = dict(tmm_evals=p.counter.calls, wall_s=time.time() - t0, best=rr.describe(p, mi, b["thick"]), rows=rows)
rr.dump(f"refplus_{pal}", out); print(out["best"]["materials"], out["best"]["R_mean_%"], out["best"]["merit"], out["tmm_evals"], out["wall_s"])
