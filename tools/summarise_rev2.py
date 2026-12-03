"""Aggregate all revision-2 results into results/rev2/SUMMARY_REV2.md (+ rev2_stats.json)."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
R = os.path.join(os.path.dirname(__file__), "..", "results")
rng = np.random.default_rng(0)

def boot_ci(x, f=np.median, B=5000):
    x = np.asarray(x); 
    if len(x) < 2: return (float(x[0]), float(x[0]))
    b = [f(rng.choice(x, len(x))) for _ in range(B)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

L, stats = [], {}
def w(s=""): L.append(s)

a = json.load(open(f"{R}/rev2/audit.json"))
w("## 1. Admissibility audit (rules i-v)")
for pal in a:
    for k, v in a[pal].items():
        w(f"- {pal} {k}: {v['n_checked']} designs, {v['n_violating']} violating"
          + (f" ({sorted({x for d in v['details'] for x in d['violations']})})" if v['n_violating'] else ""))
w()
e = json.load(open(f"{R}/rev2/cvar_estimator.json"))
w("## 2. Accuracy of the sample-average CVaR_0.9 estimator (reference: 20000 draws; 200 repeats)")
w("| Palette | design | CVaR ref (1e-3) | n | bias % | rel. SD % |"); w("|---|---|---|---|---|---|")
for pal in e:
    for k in ("nominal", "NM"):
        r = e[pal]["designs"][k]
        for n in ("n32", "n64", "n128", "n256", "n512"):
            w(f"| {pal} | {k} | {1e3*r['cvar_ref20000']:.2f} | {n[1:]} | {100*r[n]['bias']/r['cvar_ref20000']:+.1f} | {100*r[n]['rel_sd']:.1f} |")
    # pooled over all designs at n=32
    rel = [d["n32"]["rel_sd"] for d in e[pal]["designs"].values()]; bi = [d["n32"]["bias"] / d["cvar_ref20000"] for d in e[pal]["designs"].values()]
    w(f"- {pal}: over all {len(rel)} designs at n=32: bias {100*np.min(bi):+.1f}..{100*np.max(bi):+.1f} %, rel. SD {100*np.min(rel):.1f}..{100*np.max(rel):.1f} % (median {100*np.median(rel):.1f})")
    for n, dd in e[pal]["decision"].items():
        w(f"- {pal} n={n[1:]}: P(estimate ranks NM below nominal)={dd['P_NM_below_nominal']:.2f}; P(best DA below NM)={dd['P_bestDA_below_NM']:.2f}")
    w("- search-vs-test gap (median relative): " + ", ".join(f"{k} {100*v['median_rel_gap']:.0f}%" for k, v in e[pal]["search_vs_test"].items()))
w()
w("## 3. Nelder-Mead from different starts, start cost inside the 3.2e5-TMM budget")
w("| Palette | start | n seeds | start cost (median TMM) | total (median TMM) | CVaR test median (1e-3) | IQR | min | max |"); w("|---|---|---|---|---|---|---|---|---|")
for pal in ("EB", "MS"):
    fs = sorted(glob.glob(f"{R}/rev2/nmstarts_{pal}/seed*.json")); recs = [json.load(open(f)) for f in fs]
    if not recs: continue
    nom = json.load(open(f"{R}/cvar_{pal}/seed00.json"))
    for st in ("rand", "lb1", "lb16", "lb64"):
        v = [r["starts"][st] for r in recs]; c = np.array([x["cvar_test"] for x in v]) * 1e3
        w(f"| {pal} | {st} | {len(v)} | {np.median([x['start_cost_tmm'] for x in v]):.0f} | {np.median([x['total_tmm'] for x in v]):.0f} | {np.median(c):.2f} | {np.percentile(c,25):.2f}-{np.percentile(c,75):.2f} | {c.min():.2f} | {c.max():.2f} |")
        stats[f"nmstart_{pal}_{st}"] = dict(n=len(v), median=float(np.median(c)), min=float(c.min()), max=float(c.max()),
                                            frac_below_nominal=float(np.mean(c < 1e3 * nom["nominal"]["cvar_test"])))
    w(f"| {pal} | original nominal start (stored) | 1 | see text | - | {1e3*nom['methods']['NM-from-nominal']['cvar_test']:.2f} | - | - | - |")
w()
w("## 4. Warm-started CMA-ES and dual annealing (same nominal start as NM)")
w("| Palette | method | n | CVaR test median (1e-3) | IQR | min | max | NM-from-nominal (1e-3) |"); w("|---|---|---|---|---|---|---|---|")
for pal in ("EB", "MS"):
    fs = sorted(glob.glob(f"{R}/rev2/warm_{pal}/seed*.json")); recs = [json.load(open(f)) for f in fs]
    if not recs: continue
    nm = json.load(open(f"{R}/cvar_{pal}/seed00.json"))["methods"]["NM-from-nominal"]["cvar_test"]
    for k in recs[0]["methods"]:
        c = np.array([r["methods"][k]["cvar_test"] for r in recs]) * 1e3
        w(f"| {pal} | {k} | {len(c)} | {np.median(c):.2f} | {np.percentile(c,25):.2f}-{np.percentile(c,75):.2f} | {c.min():.2f} | {c.max():.2f} | {1e3*nm:.2f} |")
        stats[f"warm_{pal}_{k}"] = dict(n=len(c), median=float(np.median(c)), min=float(c.min()), max=float(c.max()))
w()
w("## 5. Main CVaR study with all available seeds (random-start methods; NM deterministic)")
w("| Palette | method | n runs | median (1e-3) | 95% bootstrap CI of median | IQR | min | max | runs below nominal | runs below NM |"); w("|---|---|---|---|---|---|---|---|---|---|")
for pal in ("EB", "MS"):
    fs = sorted(glob.glob(f"{R}/cvar_{pal}/seed*.json")); recs = [json.load(open(f)) for f in fs]
    nomv = recs[0]["nominal"]["cvar_test"]; nmv = recs[0]["methods"]["NM-from-nominal"]["cvar_test"]
    w(f"| {pal} | nominal (no robust search) | - | {1e3*nomv:.2f} | - | - | - | - | - | - |")
    w(f"| {pal} | Nelder-Mead from nominal | - | {1e3*nmv:.2f} | - | - | - | - | - | - |")
    for k in ("DA", "CMA-ES", "TT"):
        c = np.array([r["methods"][k]["cvar_test"] for r in recs]); lo, hi = boot_ci(c)
        w(f"| {pal} | {k} | {len(c)} | {1e3*np.median(c):.2f} | {1e3*lo:.2f}-{1e3*hi:.2f} | {1e3*np.percentile(c,25):.2f}-{1e3*np.percentile(c,75):.2f} | {1e3*c.min():.2f} | {1e3*c.max():.2f} | {int((c<nomv).sum())}/{len(c)} | {int((c<nmv).sum())}/{len(c)} |")
        stats[f"main_{pal}_{k}"] = dict(n=len(c), median=float(np.median(c)), ci=[lo, hi], below_nominal=int((c < nomv).sum()), below_NM=int((c < nmv).sum()),
                                        min=float(c.min()), max=float(c.max()))
open(f"{R}/rev2/SUMMARY_REV2.md", "w").write("\n".join(L) + "\n")
json.dump(stats, open(f"{R}/rev2/rev2_stats.json", "w"), indent=1)
print("\n".join(L))
