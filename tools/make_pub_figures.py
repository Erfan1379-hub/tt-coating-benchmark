"""Publication-quality figures (Scientific Reports: 88 mm single / 180 mm double column).
Vector PDF with embedded TrueType fonts, plus 600-dpi TIFF and PNG.
All numbers are read from results/*.json."""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch
import revision_runs as rr
from ttcoat import films
from ttcoat.materials import LIBRARY

R = rr.OUT
P = os.path.join(os.path.dirname(__file__), "..", "paper")
os.makedirs(P, exist_ok=True)
MM = 1 / 25.4
W2, W1 = 180 * MM, 88 * MM
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "legend.fontsize": 6.3,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "lines.linewidth": 1.0,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
    "legend.frameon": False, "axes.spines.top": True, "axes.spines.right": True,
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold"})
# Okabe-Ito colour-blind-safe palette
OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73",
          yellow="#F0E442", blue="#0072B2", verm="#D55E00", purple="#CC79A7", grey="#8C8C8C")
MC = {"TT": OI["verm"], "DA": OI["blue"], "CMA-ES": OI["purple"], "NM-from-nominal": OI["green"]}
LAB = {"TT": "TT-cross", "DA": "Dual annealing", "CMA-ES": "CMA-ES (IPOP)",
       "NM-from-nominal": "Nelder–Mead from nominal optimum"}
MATC = {"SiO2": "#9ecae1", "MgF2": "#c7e9c0", "Al2O3": "#dadaeb", "HfO2": "#fdae6b",
        "Ta2O5": "#fc9272", "TiO2": "#e6550d", "Nb2O5": "#fdd0a2"}
TITLE = {"EB": "Evaporation palette (EB)", "MS": "Sputtering palette (MS)"}
j = lambda n: json.load(open(os.path.join(R, n)))
rng = np.random.default_rng(3)


def chem(s):
    import re
    return re.sub(r"(\d)", r"$_{\1}$", s)


def _lg(v, pos=None):
    if v <= 0:
        return ""
    lead = v / 10 ** np.floor(np.log10(v) + 1e-9)
    return f"{v:g}" if round(lead) in (1, 2, 5) and abs(lead - round(lead)) < 1e-6 else ""


def logfmt(axis):
    axis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(_lg))
    axis.set_minor_formatter(matplotlib.ticker.FuncFormatter(_lg))


def label(ax, s, x=-0.14, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(P, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(P, f"{name}.tiff"), bbox_inches="tight", pad_inches=0.02,
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def best_nominal(pal, n_layers=None):
    c = [j(f"ref_{pal}.json")["best"], j(f"refplus_{pal}.json")["best"],
         j(f"needle_{pal}.json")["best"]] + j(f"tt_{pal}.json")["runs"]
    if n_layers:
        c = [x for x in c if len(x["materials"]) == n_layers]
    return min(c, key=lambda x: x["merit"])


def base(name):
    return name.split("-")[0]


# =========================================================== Figure 1
fig = plt.figure(figsize=(W2, 112 * MM))
gs = fig.add_gridspec(2, 2, height_ratios=[0.85, 1], hspace=0.22, wspace=0.25)
ax = fig.add_subplot(gs[0, :]); ax.set_xlim(0, 30); ax.set_ylim(-1.2, 10.8); ax.axis("off")
label(ax, "a", x=-0.005, y=0.97)
# schematic stack (not to scale)
x0, w = 0.8, 6.5
ax.annotate("", xy=(2.4, 9.0), xytext=(1.2, 10.3), arrowprops=dict(arrowstyle="-|>", lw=0.8))
ax.annotate("", xy=(6.5, 10.3), xytext=(5.3, 9.0), arrowprops=dict(arrowstyle="-|>", lw=0.8, ls="--"))
ax.text(6.7, 10.1, "$R(\\lambda)$", fontsize=7, va="center")
ax.text(3.8, 9.6, "air", ha="center", fontsize=6.5)
ys = 9.0
layers = ["MgF2", "Al2O3", "HfO2", "Al2O3", "HfO2", "Al2O3", "HfO2"]
for i, m in enumerate(layers):
    ys -= 0.95
    ax.add_patch(Rectangle((x0, ys), w, 0.95, fc=MATC[m], ec="k", lw=0.4))
    ax.text(x0 + w / 2, ys + 0.47, f"layer {i+1}:  {chem(m)}", ha="center", va="center", fontsize=6.2)
ax.add_patch(Rectangle((x0, ys - 1.4), w, 1.4, fc="#eeeeee", ec="k", lw=0.4, hatch="////"))
ax.text(x0 + w / 2, ys - 0.7, "BK7 substrate", ha="center", va="center", fontsize=6.3,
        bbox=dict(fc="#eeeeee", ec="none", pad=0.6))
ax.text(x0 + w / 2, ys - 2.0, "(schematic, not to scale)", ha="center", va="center", fontsize=5.6, color="0.35")
def box(x, title, lines):
    ax.add_patch(FancyBboxPatch((x, 0.6), 10.2, 8.8, boxstyle="round,pad=0.15", fc="#f7f7f7", ec="0.55", lw=0.5))
    ax.text(x + 0.35, 9.1, title, fontsize=6.6, fontweight="bold", va="top")
    ax.text(x + 0.35, 7.9, "\n".join(lines), fontsize=5.9, va="top", linespacing=1.75)
box(8.6, "Process-consistent problem", [
    "\u2022 measured $n(\\lambda)$, $k(\\lambda)$ of films from one process",
    "\u2022 at most two coating materials per stack",
    "\u2022 no two adjacent layers of the same material",
    "\u2022 MgF$_2$ admitted only as layer 1 (EB palette)",
    "\u2022 4\u20138 layers, each 10\u2013250 nm; 400\u2013800 nm band",
    "\u2022 admissible sequences: 200 (EB), 60 (MS)"])
box(19.4, "Methods compared (cost in TMM calls)", [
    "\u2022 exhaustive enumeration + multistart L-BFGS-B",
    "\u2022 needle-type synthesis, once per material pair",
    "\u2022 TT-cross with an exact constraint automaton",
    "\u2022 tolerance-aware (CVaR) design at equal cost:",
    "   TT-cross, dual annealing, CMA-ES,",
    "   Nelder\u2013Mead from the nominal optimum"])
ax.add_patch(FancyArrowPatch((7.6, 5.0), (8.5, 5.0), arrowstyle="-|>", mutation_scale=8, lw=0.8))
ax.add_patch(FancyArrowPatch((18.95, 5.0), (19.35, 5.0), arrowstyle="-|>", mutation_scale=8, lw=0.8))
wl = np.linspace(400, 800, 301)
strong = {"SiO2": OI["blue"], "MgF2": OI["green"], "Al2O3": OI["purple"], "HfO2": OI["orange"],
          "Ta2O5": OI["verm"], "TiO2": "#8B0000", "Nb2O5": OI["sky"]}
for k, pal in enumerate(("EB", "MS")):
    a = fig.add_subplot(gs[1, k])
    for name in films.PALETTES[pal]["palette"]:
        a.plot(wl, LIBRARY[name](wl).real, color=strong[base(name)], lw=1.1, label=chem(base(name)))
    a.plot(wl, LIBRARY["BK7"](wl).real, "k--", lw=0.8, label="BK7")
    a.set_xlim(400, 800); a.set_ylim(1.3, 2.65)
    a.set_xlabel("Wavelength (nm)"); a.set_ylabel("Refractive index $n$")
    a.set_title(TITLE[pal], pad=3)
    a.legend(loc="center right", bbox_to_anchor=(1.0, 0.36), ncol=2, handlelength=1.4, columnspacing=0.8)
    label(a, "bc"[k], x=-0.12)
save(fig, "Fig1")

# =========================================================== Figure 2
fig, axs = plt.subplots(2, 2, figsize=(W2, 105 * MM), gridspec_kw=dict(height_ratios=[1.35, 1], hspace=0.42, wspace=0.22))
for col, pal in enumerate(("EB", "MS")):
    b = best_nominal(pal)
    p = rr.problem(pal)
    wl = np.linspace(400, 800, 201)
    p.__init__(name=pal, palette=p.palette, n_layers=len(b["materials"]), wl=wl, d_min=10, d_max=250, substrate="BK7")
    m = np.array([p.palette.index(s) for s in b["materials"]]); d = np.array(b["thick"])
    R0 = 100 * p.spectra(m[None], d[None], count=False)[0, :, 0]
    E = rng.normal(0, 2.0, (2000, len(d)))
    RR = 100 * p.spectra(np.repeat(m[None], 2000, 0), np.clip(d + E, 0, None), count=False)[:, :, 0]
    a = axs[0, col]
    a.fill_between(wl, np.percentile(RR, 5, 0), np.percentile(RR, 95, 0), color="0.88", lw=0, label="5–95% range")
    a.fill_between(wl, np.percentile(RR, 25, 0), np.percentile(RR, 75, 0), color="0.72", lw=0, label="25–75% range")
    a.plot(wl, R0, color="k", lw=1.1, label="nominal design")
    a.set_xlim(400, 800); a.set_ylim(0, 2.6 if pal == "MS" else 1.55)
    a.set_xlabel("Wavelength (nm)"); a.set_ylabel("Reflectance (%)")
    a.set_title(f"{TITLE[pal]}:  $\\bar R$ = {b['R_mean_%']:.2f}%,  $R_{{\\max}}$ = {b['R_max_%']:.2f}%", pad=3)
    a.legend(loc="upper center", ncol=3, handlelength=1.5, columnspacing=1.0, frameon=True, framealpha=0.92, edgecolor="none", facecolor="white")
    label(a, "ab"[col], x=-0.11)
    # index depth profile
    a = axs[1, col]
    z = 0.0
    nref = [LIBRARY[s](np.array([550.0])).real[0] for s in b["materials"]]
    a.plot([-60, 0], [1, 1], color="k", lw=1.0)
    for s, t, n in zip(b["materials"], d, nref):
        a.add_patch(Rectangle((z, 1.0), t, n - 1.0, fc=MATC[base(s)], ec="k", lw=0.4))
        a.text(z + t / 2, n + 0.03, chem(base(s)), ha="center", va="bottom", fontsize=5.2, rotation=90 if t < 35 else 0)
        z += t
    ns = LIBRARY["BK7"](np.array([550.0])).real[0]
    a.add_patch(Rectangle((z, 1.0), 60, ns - 1.0, fc="#eeeeee", ec="k", lw=0.4, hatch="////"))
    a.text(z + 30, ns + 0.03, "BK7", ha="center", va="bottom", fontsize=5.2)
    a.text(-30, 1.03, "air", ha="center", va="bottom", fontsize=5.2)
    a.set_xlim(-60, z + 60); a.set_ylim(1.0, 2.85)
    a.set_xlabel("Physical depth from air side (nm)"); a.set_ylabel("$n$ at 550 nm")
    a.text(0.01, 0.96, f"{len(d)} layers, total {d.sum():.0f} nm", transform=a.transAxes, ha="left", va="top", fontsize=6)
    label(a, "cd"[col], x=-0.11)
save(fig, "Fig2")

# =========================================================== Figure 3
fig = plt.figure(figsize=(W2, 118 * MM))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.95], hspace=0.38, wspace=0.42)
for k, pal in enumerate(("EB", "MS")):
    a = fig.add_subplot(gs[0, k])
    tt = j(f"tt_{pal}.json"); ref = j(f"ref_{pal}.json"); rp = j(f"refplus_{pal}.json"); nd = j(f"needle_{pal}.json")
    y = np.array([r["R_mean_%"] for r in tt["runs"]])
    x = rng.uniform(-0.16, 0.16, len(y))
    q1, med, q3 = np.percentile(y, [25, 50, 75])
    a.add_patch(Rectangle((-0.3, q1), 0.6, q3 - q1, fc=MC["TT"], alpha=0.12, ec=MC["TT"], lw=0.8))
    a.plot([-0.3, 0.3], [med, med], color=MC["TT"], lw=1.5)
    a.scatter(x, y, s=12, color=MC["TT"], ec="white", lw=0.3, zorder=3, label="TT-cross: 20 seeds, 4×10$^4$ TMM each (box: IQR)")
    e = min(ref["best"]["R_mean_%"], rp["best"]["R_mean_%"])
    a.axhline(e, color="k", ls="--", lw=0.9, label=f"Exhaustive enumeration: {ref['tmm_evals']/1e6:.2f}×10$^6$ TMM")
    a.axhline(nd["best"]["R_mean_%"], color=OI["orange"], ls=":", lw=1.4,
              label=f"Needle-type, all pairs: {nd['total_calls']/1e5:.1f}×10$^5$ TMM")
    a.set_yscale("log"); a.set_xticks([]); a.set_xlim(-1.2, 1.2); a.set_ylim(0.15, 100)
    a.set_yticks([0.2, 0.5, 1, 2, 5, 10, 20]); a.set_yticklabels(["0.2", "0.5", "1", "2", "5", "10", "20"])
    a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_ylabel("Mean reflectance $\\bar R$ (%)")
    a.set_title(TITLE[pal], pad=3)
    a.legend(loc="upper center", fontsize=5.8, handlelength=1.8)
    label(a, "ab"[k], x=-0.16)
for k, pal in enumerate(("EB", "MS")):
    a = fig.add_subplot(gs[1, k])
    rows = sorted(((" / ".join(chem(base(s_)) for s_ in key.split("/")), 100 * v["merit"])
                   for key, v in j(f"ref_{pal}.json")["best_by_pair"].items()), key=lambda r: r[1])
    yy = np.arange(len(rows))
    a.barh(yy, [r[1] for r in rows], color=OI["blue"] if pal == "EB" else OI["verm"], height=0.7)
    a.set_yticks(yy); a.set_yticklabels([r[0] for r in rows], fontsize=6); a.invert_yaxis()
    a.set_xscale("log"); a.set_xlabel("Best RMS reflectance $F$ of the material pair (%)")
    a.tick_params(axis="y", length=0)
    a.set_title(f"{TITLE[pal]}: all admissible pairs" + (" (+ optional MgF$_2$ cap)" if pal == "EB" else ""), pad=3)
    a.set_xticks([0.2, 0.5, 1, 2, 5, 10]); a.set_xticklabels(["0.2", "0.5", "1", "2", "5", "10"])
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    label(a, "cd"[k], x=-0.36)
save(fig, "Fig3")

# =========================================================== Figure 4
fig, axs = plt.subplots(2, 2, figsize=(W2, 112 * MM), gridspec_kw=dict(hspace=0.42, wspace=0.26))
for col, pal in enumerate(("EB", "MS")):
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(R, f"cvar_{pal}", "seed*.json")))]
    a = axs[0, col]
    grid = np.linspace(2e3, 3.2e5, 200)
    for k in MC:
        C = []
        for r in recs:
            c = np.array(r["methods"][k]["curve_c"], float); v = np.array(r["methods"][k]["curve_v"])
            if len(c): C.append(np.interp(grid, c, v, left=np.nan, right=v[-1]))
        C = np.array(C)
        a.plot(grid / 1e5, 1e3 * np.nanmedian(C, 0), color=MC[k], lw=1.2, label=LAB[k])
        if C.shape[0] > 1 and k != "NM-from-nominal":
            a.fill_between(grid / 1e5, 1e3 * np.nanpercentile(C, 25, 0), 1e3 * np.nanpercentile(C, 75, 0), color=MC[k], alpha=0.15, lw=0)
    a.axhline(1e3 * recs[0]["nominal"]["cvar_search"], color="k", ls="--", lw=0.8, label="nominal optimum, no robust search")
    a.set_yscale("log"); a.set_xlim(0, 3.2)
    a.set_xlabel("TMM evaluations (×10$^5$)"); a.set_ylabel("CVaR$_{0.9}$ (×10$^{-3}$), search sample\n(median, band: IQR over seeds)")
    logfmt(a.yaxis)
    a.set_title(f"{TITLE[pal]}, {len(recs)} seeds", pad=3)
    a.legend(loc="upper right", fontsize=5.6)
    label(a, "ab"[col], x=-0.15)
    b = axs[1, col]
    order = ["NM-from-nominal", "DA", "CMA-ES", "TT"]
    for i, k in enumerate(order):
        y = 1e3 * np.array([r["methods"][k]["cvar_test"] for r in recs])
        b.scatter(np.full(len(y), i) + rng.uniform(-0.13, 0.13, len(y)), y, s=13, color=MC[k], ec="white", lw=0.3, zorder=3)
        b.plot([i - 0.28, i + 0.28], [np.median(y)] * 2, color=MC[k], lw=1.5)
    b.axhline(1e3 * recs[0]["nominal"]["cvar_test"], color="k", ls="--", lw=0.8)
    b.text(3.45, 1e3 * recs[0]["nominal"]["cvar_test"], "nominal\noptimum", fontsize=5.4, va="center", ha="left")
    b.set_xticks(range(4)); b.set_xticklabels(["Nelder–Mead\n(from nominal)", "Dual\nannealing", "CMA-ES", "TT-cross"])
    b.set_xlim(-0.6, 4.1); b.set_yscale("log")
    b.set_ylabel("CVaR$_{0.9}$ (×10$^{-3}$),\nindependent test sample")
    logfmt(b.yaxis)
    label(b, "cd"[col], x=-0.15)
save(fig, "Fig4")

# =========================================================== Figure 5
pen = j("pen_EB.json")
arms = [k for k in pen if not k.startswith("_")]
names = ["Exact\nautomaton", "Penalty\n$\\mu$ = 0.1", "Penalty\n$\\mu$ = 1", "Penalty\n$\\mu$ = 10", "Uncon-\nstrained"]
fig, axs = plt.subplots(1, 2, figsize=(W2, 55 * MM), gridspec_kw=dict(wspace=0.28))
colors = [OI["green"], OI["sky"], OI["blue"], "#004c80", OI["grey"]]
axs[0].bar(range(len(arms)), [20 * pen[a]["feasible_frac"] for a in arms], color=colors, width=0.65)
for i, a_ in enumerate(arms):
    axs[0].text(i, 20 * pen[a_]["feasible_frac"] + 0.4, f"{int(round(20*pen[a_]['feasible_frac']))}/20", ha="center", fontsize=6)
axs[0].set_xticks(range(len(arms))); axs[0].set_xticklabels(names)
axs[0].set_ylabel("Feasible results (of 20 seeds)"); axs[0].set_ylim(0, 22.5); axs[0].set_yticks([0, 5, 10, 15, 20])
label(axs[0], "a", x=-0.13)
for i, a_ in enumerate(arms):
    y = 1e3 * np.array(pen[a_]["merits"]); f = np.array(pen[a_]["feasible"], bool)
    x = i + rng.uniform(-0.15, 0.15, len(y))
    axs[1].scatter(x[f], y[f], s=10, color=colors[i], ec="white", lw=0.3, zorder=3)
    axs[1].scatter(x[~f], y[~f], s=10, facecolor="none", edgecolor="k", lw=0.6, zorder=3)
    axs[1].plot([i - 0.28, i + 0.28], [np.median(y)] * 2, color="k", lw=1.2)
axs[1].scatter([], [], s=10, color="0.4", label="feasible"); axs[1].scatter([], [], s=10, facecolor="none", edgecolor="k", label="infeasible")
axs[1].legend(loc="upper left")
axs[1].set_xticks(range(len(arms))); axs[1].set_xticklabels(names)
axs[1].set_yscale("log"); axs[1].set_ylabel("RMS reflectance merit $F$ (×10$^{-3}$)"); logfmt(axs[1].yaxis)
label(axs[1], "b", x=-0.15)
save(fig, "Fig5")

# =========================================================== Figure 6
rk = j("rank_real.json")
fig, axs = plt.subplots(1, 2, figsize=(W2, 55 * MM), gridspec_kw=dict(wspace=0.25))
for k, pal in enumerate(("EB", "MS")):
    a = axs[k]; v = rk[pal]; x = np.arange(1, len(v["eff_rank"]) + 1)
    a.semilogy(x, v["max_bond"], color="0.55", ls=":", marker="", lw=1.0, label="largest possible rank")
    a.semilogy(x, v["control_eff_rank"], color=OI["blue"], marker="s", ms=3, lw=0.9, label="entries randomly permuted")
    a.semilogy(x, v["eff_rank"], color=OI["verm"], marker="o", ms=3, lw=1.1, label="merit tensor")
    a.set_xlabel("QTT unfolding (cut position)"); a.set_ylabel("Effective rank ($\\epsilon$ = 10$^{-2}$)")
    a.set_xticks(x); a.set_title(TITLE[pal], pad=3); a.set_ylim(1, 1000)
    a.legend(loc="upper left")
    label(a, "ab"[k], x=-0.13)
save(fig, "Fig6")
print("ok")
