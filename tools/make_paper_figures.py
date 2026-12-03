"""Figures for the Scientific Reports benchmark manuscript (path A).
All numbers are read from results/*.json. Output: paper/fig*.pdf/png"""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import revision_runs as rr
from ttcoat import films
from ttcoat.materials import LIBRARY

R = rr.OUT
P = os.path.join(os.path.dirname(__file__), "..", "paper")
os.makedirs(P, exist_ok=True)
plt.rcParams.update({"font.size": 8.5, "axes.linewidth": 0.7, "lines.linewidth": 1.2,
                     "font.family": "DejaVu Sans", "savefig.dpi": 300})
j = lambda n: json.load(open(os.path.join(R, n)))
MC = {"TT": "#c0392b", "DA": "#2c7fb8", "CMA-ES": "#7b3294", "NM-from-nominal": "#1a9641"}
LAB = {"TT": "TT-cross", "DA": "Dual annealing", "CMA-ES": "CMA-ES (IPOP)",
       "NM-from-nominal": "Nelder–Mead from nominal optimum"}
TITLE = {"EB": "Evaporation palette (EB)", "MS": "Sputtering palette (MS)"}


def save(fig, name):
    fig.savefig(os.path.join(P, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(P, name + ".png"), bbox_inches="tight")
    plt.close(fig)


def best_nominal(pal):
    c = [j(f"ref_{pal}.json")["best"], j(f"refplus_{pal}.json")["best"],
         j(f"needle_{pal}.json")["best"]] + j(f"tt_{pal}.json")["runs"]
    return min(c, key=lambda x: x["merit"])


# ---- Fig 1: optical constants
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
wl = np.linspace(400, 800, 201)
for a, pal in zip(ax, ("EB", "MS")):
    for name in films.PALETTES[pal]["palette"]:
        n = LIBRARY[name](wl)
        a.plot(wl, n.real, color=LIBRARY[name].color, label=name)
    n_s = LIBRARY["BK7"](wl)
    a.plot(wl, n_s.real, "k--", lw=0.8, label="BK7 substrate")
    a.set_xlabel("Wavelength (nm)"); a.set_title(TITLE[pal], fontsize=9)
    a.legend(fontsize=6.5, frameon=False, ncol=2)
ax[0].set_ylabel("Refractive index $n$")
save(fig, "fig1_optical_constants")

# ---- Fig 2: best designs with tolerance band
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
rng = np.random.default_rng(3)
for a, pal in zip(ax, ("EB", "MS")):
    b = best_nominal(pal)
    p = rr.problem(pal); p.wl = np.linspace(400, 800, 161)
    p.__init__(name=pal, palette=p.palette, n_layers=len(b["materials"]), wl=p.wl,
               d_min=10, d_max=250, substrate="BK7")
    m = np.array([p.palette.index(s) for s in b["materials"]]); d = np.array(b["thick"])
    R0 = 100 * p.spectra(m[None], d[None], count=False)[0, :, 0]
    E = rng.normal(0, 2.0, (1000, len(d)))
    RR = 100 * p.spectra(np.repeat(m[None], 1000, 0), np.clip(d + E, 0, None), count=False)[:, :, 0]
    a.fill_between(p.wl, np.percentile(RR, 10, 0), np.percentile(RR, 90, 0), color="0.8",
                   label="10–90% band, $\\sigma$ = 2 nm")
    a.plot(p.wl, R0, "k", label=f"nominal, $\\bar R$ = {b['R_mean_%']:.2f}%")
    a.set_xlabel("Wavelength (nm)"); a.set_title(TITLE[pal], fontsize=9)
    a.set_ylim(0, 2.0); a.legend(fontsize=7, frameon=False, loc="upper center")
    txt = "\n".join(f"{i+1}: {s.split('-')[0]} {t:.1f} nm" for i, (s, t) in
                    enumerate(zip(b["materials"], b["thick"])))
    a.text(0.98, 0.97 - 0.18, "air side\n" + txt, transform=a.transAxes, ha="right", va="top",
           fontsize=5.8, family="monospace")
ax[0].set_ylabel("Reflectance (%)")
save(fig, "fig2_best_designs")

# ---- Fig 3: nominal problem, TT seed spread vs deterministic references
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=False)
for a, pal in zip(ax, ("EB", "MS")):
    tt = j(f"tt_{pal}.json"); ref = j(f"ref_{pal}.json"); rp = j(f"refplus_{pal}.json")
    nd = j(f"needle_{pal}.json")
    y = np.array([r["R_mean_%"] for r in tt["runs"]])
    a.scatter(rng.uniform(-0.15, 0.15, len(y)), y, s=14, color=MC["TT"], label="TT-cross, 20 seeds (40 k TMM each)")
    a.hlines(np.median(y), -0.3, 0.3, color=MC["TT"])
    e = min(ref["best"]["R_mean_%"], rp["best"]["R_mean_%"])
    a.axhline(e, color="k", ls="--", lw=0.9, label=f"exhaustive enumeration ({ref['tmm_evals']/1e6:.1f} M TMM)")
    a.axhline(nd["best"]["R_mean_%"], color="#e6a100", ls=":", lw=1.3,
              label=f"needle-type, all pairs ({nd['total_calls']/1e3:.0f} k TMM)")
    a.set_yscale("log"); a.set_xticks([]); a.set_xlim(-1, 1)
    a.set_title(TITLE[pal], fontsize=9); a.legend(fontsize=6.3, frameon=False, loc="upper right")
ax[0].set_ylabel(r"Mean reflectance $\bar R$ (%), 400–800 nm")
save(fig, "fig3_nominal_benchmark")

# ---- Fig 4: CVaR study
fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.0))
for col, pal in enumerate(("EB", "MS")):
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(R, f"cvar_{pal}", "seed*.json")))]
    a = ax[0, col]
    grid = np.linspace(2e3, 3.2e5, 160)
    for k in MC:
        curves = []
        for r in recs:
            c = np.array(r["methods"][k]["curve_c"], float); v = np.array(r["methods"][k]["curve_v"])
            if len(c) == 0: continue
            curves.append(np.interp(grid, c, v, left=np.nan, right=v[-1]))
        C = np.array(curves)
        a.plot(grid / 1e3, np.nanmedian(C, 0), color=MC[k], label=LAB[k])
    a.axhline(recs[0]["nominal"]["cvar_search"], color="k", ls="--", lw=0.9,
              label="nominal optimum (no robust search)")
    a.set_yscale("log"); a.set_xlabel("TMM evaluations (thousands)")
    a.set_title(TITLE[pal] + f", {len(recs)} seeds", fontsize=9)
    if col == 0: a.set_ylabel("CVaR$_{0.9}$ on search sample\n(median best so far)")
    a.legend(fontsize=6, frameon=False)
    b = ax[1, col]
    for i, k in enumerate(MC):
        y = [r["methods"][k]["cvar_test"] for r in recs]
        b.scatter(np.full(len(y), i) + rng.uniform(-0.12, 0.12, len(y)), y, s=14, color=MC[k])
        b.hlines(np.median(y), i - 0.25, i + 0.25, color=MC[k])
    b.axhline(recs[0]["nominal"]["cvar_test"], color="k", ls="--", lw=0.9)
    b.set_xticks(range(len(MC))); b.set_xticklabels(["TT", "DA", "CMA-ES", "NM\n(nominal start)"])
    b.set_yscale("log")
    if col == 0: b.set_ylabel("CVaR$_{0.9}$ on independent\n2000-draw test sample")
fig.tight_layout()
save(fig, "fig4_cvar_benchmark")

# ---- Fig 5: constraint handling
pen = j("pen_EB.json")
arms = [k for k in pen if not k.startswith("_")]
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
lab = [a.replace("penalty ", "penalty\n").replace("tensor", "exact\nautomaton") for a in arms]
ax[0].bar(range(len(arms)), [pen[a]["feasible_frac"] for a in arms], color="0.55")
ax[0].set_xticks(range(len(arms))); ax[0].set_xticklabels(lab, fontsize=7)
ax[0].set_ylabel("Feasible runs (fraction of 20)"); ax[0].set_ylim(0, 1.05)
for i, a in enumerate(arms):
    y = np.array(pen[a]["merits"]); f = np.array(pen[a]["feasible"], bool)
    x = i + rng.uniform(-0.15, 0.15, len(y))
    ax[1].scatter(x[f], y[f], s=10, color="k"); ax[1].scatter(x[~f], y[~f], s=10, facecolor="none", edgecolor="r")
    ax[1].hlines(np.median(y), i - 0.25, i + 0.25, color="0.4")
ax[1].set_xticks(range(len(arms))); ax[1].set_xticklabels(lab, fontsize=7)
ax[1].set_yscale("log"); ax[1].set_ylabel("Merit (open red: infeasible)")
fig.tight_layout(); save(fig, "fig5_constraints")

# ---- Fig 6: rank
rk = j("rank_real.json")
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
for a, pal in zip(ax, ("EB", "MS")):
    v = rk[pal]; x = np.arange(1, len(v["eff_rank"]) + 1)
    a.semilogy(x, v["max_bond"], "k:", label="maximum possible")
    a.semilogy(x, v["control_eff_rank"], "s-", color="0.6", ms=3, label="entries randomly permuted")
    a.semilogy(x, v["eff_rank"], "o-", color=MC["TT"], ms=3, label="merit tensor")
    a.set_xlabel("QTT bond (cut position)"); a.set_title(TITLE[pal], fontsize=9)
    a.legend(fontsize=6.5, frameon=False)
ax[0].set_ylabel("Effective rank ($\\epsilon=10^{-2}$)")
fig.tight_layout(); save(fig, "fig6_rank")
print("figures written to", os.path.abspath(P))
