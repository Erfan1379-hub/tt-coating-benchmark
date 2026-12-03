"""Collect every revision result into one markdown table file."""
import json, os, glob
import numpy as np
R = os.path.join(os.path.dirname(__file__), "..", "results")
L = []
def j(n): return json.load(open(os.path.join(R, n)))
for pal in ("EB", "MS"):
    L.append(f"\n## Palette {pal}\n")
    ref = j(f"ref_{pal}.json"); rp = j(f"refplus_{pal}.json"); nd = j(f"needle_{pal}.json"); tt = j(f"tt_{pal}.json")
    L.append("| Method | TMM evaluations | R_mean % (median over seeds) | best R_mean % | best design |")
    L.append("|---|---|---|---|---|")
    L.append(f"| Exhaustive enumeration + 16-start L-BFGS | {ref['tmm_evals']:,} | - | {ref['best']['R_mean_%']:.3f} | {'/'.join(ref['best']['materials'])} |")
    L.append(f"| Top-3 pairs, 64-start L-BFGS | {rp['tmm_evals']:,} | - | {rp['best']['R_mean_%']:.3f} | {'/'.join(rp['best']['materials'])} |")
    L.append(f"| Needle, all pairs | {nd['total_calls']:,} | - | {nd['best']['R_mean_%']:.3f} | {'/'.join(nd['best']['materials'])} |")
    Rm = [r['R_mean_%'] for r in tt['runs']]; b = min(tt['runs'], key=lambda r: r['merit'])
    L.append(f"| TT + material-set automaton (20 seeds) | {tt['budget']:,}/seed | {np.median(Rm):.3f} (IQR {np.percentile(Rm,25):.3f}-{np.percentile(Rm,75):.3f}) | {b['R_mean_%']:.3f} | {'/'.join(b['materials'])} |")
    fs = sorted(glob.glob(os.path.join(R, f"cvar_{pal}", "seed*.json")))
    if fs:
        recs = [json.load(open(f)) for f in fs]
        L.append(f"\nCVaR_0.9 thickness design, sequence {'/'.join(recs[0]['sequence'])}, budget {recs[0]['budget_tmm']:,} TMM, {len(recs)} seeds; out-of-sample (2000 draws):\n")
        L.append("| Method | CVaR test median | CVaR test best | R_mean p90 % (median) | yield R<0.5% (median) |")
        L.append("|---|---|---|---|---|")
        n = recs[0]["nominal"]
        L.append(f"| Nominal optimum (no robust search) | {n['cvar_test']:.5f} | - | {n['R_p90']:.3f} | {n['yield_R_below_0p5']:.3f} |")
        for k in recs[0]["methods"]:
            v = [r["methods"][k] for r in recs]
            L.append(f"| {k} | {np.median([x['cvar_test'] for x in v]):.5f} | {min(x['cvar_test'] for x in v):.5f} | {np.median([x['R_p90'] for x in v]):.3f} | {np.median([x['yield_R_below_0p5'] for x in v]):.3f} |")
pen = j("pen_EB.json")
L.append("\n## Constraint handling (EB, 20 seeds, no-repeat + 450 nm total)\n")
L.append("| Arm | feasible fraction | median merit |"); L.append("|---|---|---|")
for k, v in pen.items():
    if k.startswith("_"): continue
    L.append(f"| {k} | {v['feasible_frac']:.2f} | {v['median_merit']:.5f} |")
open(os.path.join(R, "SUMMARY.md"), "w").write("\n".join(L))
print("\n".join(L))
rk = j("rank_real.json")
L2 = ["\n## Merit-tensor effective rank, measured film data (4 layers, 2 bits, eps=1e-2)\n",
      "| Palette | max effective rank | max for permuted control | max possible |", "|---|---|---|---|"]
for k, v in rk.items():
    L2.append(f"| {k} | {max(v['eff_rank'])} | {max(v['control_eff_rank'])} | {max(v['max_bond'])} |")
open(os.path.join(R, "SUMMARY.md"), "a").write("\n".join(L2))
print("\n".join(L2))
