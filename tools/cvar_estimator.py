"""Accuracy of the sample-average CVaR_0.9 estimator used during search.

For every stored CVaR design (nominal, Nelder-Mead, TT, DA, CMA-ES) the
'true' CVaR is taken from 20000 independent error draws; estimates from
n in {32,64,128,256,512} draws are repeated 200 times with fresh draws
(nested subsets of one pool of 512) to give bias and standard deviation.
Also: probability that a 32-draw estimate ranks Nelder-Mead below the
nominal design, and the search-vs-test gap (overfitting) of each optimizer.
Usage: python tools/cvar_estimator.py -> results/rev2/cvar_estimator.json"""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import revision_runs as rr

SIG, ALPHA, NS, REPS, NREF = 2.0, 0.9, (32, 64, 128, 256, 512), 200, 20000

def cvar(f_sorted_desc_or_any, n):
    k = max(1, int(np.ceil((1 - ALPHA) * n)))
    return np.sort(f_sorted_desc_or_any)[-k:].mean()

out = {}
for pal in ("EB", "MS"):
    p = rr.problem(pal)
    files = sorted(glob.glob(f"{rr.OUT}/cvar_{pal}/seed*.json"))
    recs = [json.load(open(f)) for f in files]
    seq = recs[0]["sequence"]; N = len(seq)
    m = np.array([p.palette.index(s) for s in seq]); p.n_layers = N
    designs = {"nominal": recs[0]["nominal"]["thick"], "NM": recs[0]["methods"]["NM-from-nominal"]["thick"]}
    for r in recs:
        for k in ("TT", "DA", "CMA-ES"):
            designs[f"{k}_s{r['seed']}"] = r["methods"][k]["thick"]
    rng_ref = np.random.default_rng(424242)
    E_ref = rng_ref.normal(0, SIG, (NREF, N))
    rng_pool = np.random.default_rng(777)
    E_pool = rng_pool.normal(0, SIG, (REPS, max(NS), N))

    def merits(d, E):
        Ef = E.reshape(-1, N); outs = []
        for i in range(0, len(Ef), 4096):
            T = np.clip(np.asarray(d)[None] + Ef[i:i + 4096], 0, None)
            R = p.spectra(np.repeat(m[None], len(T), 0), T, count=False)
            outs.append(p.merit_from_R(R))
        return np.concatenate(outs)

    res, pools = {}, {}
    cdir = f"{rr.OUT}/rev2/est_cache_{pal}"; os.makedirs(cdir, exist_ok=True)
    for name, d in designs.items():
        d = np.clip(np.asarray(d, float), rr.D_MIN, rr.D_MAX)
        cf = f"{cdir}/{name}.npz"
        if os.path.exists(cf):
            z = np.load(cf); true = float(z["true"]); fp = z["fp"]
        else:
            f_ref = merits(d, E_ref); true = cvar(f_ref, NREF)
            fp = merits(d, E_pool).reshape(REPS, max(NS))
            np.savez(cf, true=true, fp=fp)
        pools[name] = fp
        row = dict(cvar_ref20000=float(true))
        for n in NS:
            est = np.array([cvar(fp[r, :n], n) for r in range(REPS)])
            row[f"n{n}"] = dict(mean=float(est.mean()), bias=float(est.mean() - true),
                                sd=float(est.std(ddof=1)), rel_sd=float(est.std(ddof=1) / true))
        res[name] = row
        print(pal, name, round(true, 5), "n32 bias %.2f%% sd %.2f%%" % (100 * row["n32"]["bias"] / true, 100 * row["n32"]["rel_sd"]), flush=True)
    # decision reliability: does a 32-draw estimate rank NM below nominal / DA-best below NM?
    rel = {}
    for n in NS:
        est = lambda nm: np.array([cvar(pools[nm][r, :n], n) for r in range(REPS)])
        rel[f"n{n}"] = dict(P_NM_below_nominal=float(np.mean(est("NM") < est("nominal"))))
        das = [k for k in designs if k.startswith("DA_")]
        bestda = min(das, key=lambda k: res[k]["cvar_ref20000"])
        rel[f"n{n}"]["best_DA"] = bestda
        rel[f"n{n}"]["P_bestDA_below_NM"] = float(np.mean(est(bestda) < est("NM")))
    gap = {}
    for k in ("TT", "DA", "CMA-ES", "NM-from-nominal"):
        s = np.array([r["methods"][k]["cvar_search"] for r in recs]); t = np.array([r["methods"][k]["cvar_test"] for r in recs])
        gap[k] = dict(median_search=float(np.median(s)), median_test=float(np.median(t)),
                      median_rel_gap=float(np.median((t - s) / s)))
    out[pal] = dict(designs=res, decision=rel, search_vs_test=gap, n_ref=NREF, reps=REPS)
json.dump(out, open(f"{rr.OUT}/rev2/cvar_estimator.json", "w"), indent=1)
