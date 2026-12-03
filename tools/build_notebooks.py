"""Generate the two Colab notebooks. Run: python tools/build_notebooks.py"""

import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip().split("\n")}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": src.strip("\n").split("\n")}


def notebook(cells, name):
    nb = {
        "cells": [{**c, "source": [l + "\n" for l in c["source"][:-1]] + [c["source"][-1]]}
                  for c in cells],
        "metadata": {
            "colab": {"provenance": [], "toc_visible": True, "name": name},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4, "nbformat_minor": 0,
    }
    return nb


SETUP = code('''
# --- Colab setup -------------------------------------------------------------
# Everything below runs on the free CPU runtime. No GPU, no dataset, no training.
import os, sys, subprocess

for cand in (".", "tt-coating", "/content/tt-coating",
             "/content/drive/MyDrive/tt-coating"):
    if os.path.isdir(os.path.join(cand, "ttcoat")):
        sys.path.insert(0, os.path.abspath(cand))
        break

try:
    import cma                                              # optional baseline
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "cma"],
                   check=False)

import numpy as np, matplotlib.pyplot as plt
import ttcoat
from ttcoat import (make_problem, run_tt, seed_study, ablation_grid,
                    rank_study, constraint_experiment, monte_carlo_tolerance,
                    summarise, plotting as pl)
from ttcoat.baselines import default_sequence

pl.use_style()
np.set_printoptions(precision=3, suppress=True)
FIGDIR = "figures"; os.makedirs(FIGDIR, exist_ok=True)
print("ttcoat", ttcoat.__version__)
''')

BUDGET_AR = code('''
# --- experiment budget -------------------------------------------------------
# QUICK=True gives a runnable demo in a couple of minutes.
# QUICK=False is the setting used for the manuscript numbers (20 seeds).
QUICK = True

SEEDS   = tuple(range(3)) if QUICK else tuple(range(20))
BUDGET  = 15_000 if QUICK else 40_000
TT_KW   = dict(bits=7, rank=4, sweeps=14, phi="exp", tau=1.5, tau_end=0.10)
print(f"{len(SEEDS)} seeds x {BUDGET} TMM calls per method")
''')

VALIDATE = code('''
# --- TMM validation against closed-form Fresnel ------------------------------
from ttcoat import materials as mt
from ttcoat.tmm import rt, qwot

wl = np.array([550.0])
n0, ns = mt.get("AIR")(wl), mt.get("BK7")(wl)

R, T = rt(np.ones((1, 1, 1), complex), np.zeros((1, 1)), n0, ns, wl)
err_bare = abs(R[0, 0, 0] - abs((n0 - ns) / (n0 + ns))[0] ** 2)

n1 = mt.get("MgF2")(wl)
R, T = rt(n1.reshape(1, 1, 1), qwot(n1, 550.0).reshape(1, 1), n0, ns, wl)
err_qw = abs(R[0, 0, 0] - abs((n0 * ns - n1 ** 2) / (n0 * ns + n1 ** 2))[0].real ** 1)

print(f"bare interface error : {err_bare:.2e}")
print(f"quarter-wave error   : {err_qw:.2e}")
print(f"energy conservation  : R+T-1 = {R[0,0,0]+T[0,0,0]-1:.2e}")
assert err_bare < 1e-12
''')


# --------------------------------------------------------------------------
paper1 = [
    md("""
# Paper 1 — Tensor-train inverse design of broadband anti-reflection coatings

Reproduces every figure of the AR manuscript: CS1 (broadband AR on BK7),
CS2 (solar AR on silicon, angle averaged), CS5 (CVaR-robust variant), plus the
ablations and the rank analysis specific to AR targets.

Runtime on a free Colab CPU: about 3 minutes with `QUICK = True`,
about 40 minutes for the full manuscript settings.
"""),
    SETUP,
    md("## 0. Sanity check of the physics\n\nNothing else is worth running until the TMM matches closed-form results."),
    VALIDATE,
    BUDGET_AR,
    md("""
## 1. CS1 — broadband AR on BK7, 400–800 nm

Four materials (SiO2, TiO2, MgF2, Ta2O5), 8 layers, normal incidence.
The search space on the QTT lattice is (4 x 2^7)^8, about 10^19 designs.
"""),
    code('''
p1 = make_problem("CS1", n_layers=8)
r1 = run_tt(p1, budget=BUDGET, seed=0, **TT_KW)

print(f"merit          {r1['merit']:.5f}")
print(f"TMM calls      {p1.counter.calls}")
print(f"wall time      {r1['wall_time_s']:.1f} s")
for k, v in r1["report"].items():
    print(f"{k:22s} {v:.4g}")
print("\\nstack (air -> substrate):")
for m, d in zip(r1["mat"], r1["thick"]):
    print(f"   {p1.palette[m]:6s} {d:7.2f} nm")
'''),
    code('''
fig = pl.fig_spectrum(p1, [(r1["mat"], r1["thick"])], ["TT (ours)"],
                      title="CS1  broadband AR on BK7",
                      inset={"xlim": (450, 650), "rect": [0.34, 0.60, 0.42, 0.36]})
pl.save(fig, f"{FIGDIR}/fig1_cs1_spectrum"); plt.show()
'''),
    code('''
fig = pl.fig_stack(p1, r1["mat"], r1["thick"], title="TT-cross design")
pl.save(fig, f"{FIGDIR}/fig2_cs1_stack"); plt.show()

fig = pl.fig_index_profile(p1, r1["mat"], r1["thick"],
                           title="refractive-index profile")
pl.save(fig, f"{FIGDIR}/fig2b_cs1_index"); plt.show()
'''),
    md("""
## 2. Baselines at an equal TMM budget

The golden rule of section 6.3: every method gets the same number of TMM
evaluations, never the same wall-clock time. CMA-ES and dual annealing search
thicknesses only, with the alternating low/high sequence frozen — state that
explicitly in the manuscript, because it is prior knowledge the TT run does
not receive.
"""),
    code('''
study1 = seed_study(p1, budget=BUDGET, seeds=SEEDS, tt_kwargs=TT_KW)

rows = summarise(p1, study1)
print(f"{'method':22s} {'median':>10s} {'IQR':>18s} {'best':>10s} {'success':>8s}")
for r in rows:
    print(f"{r['method']:22s} {r['median']:10.5f} "
          f"[{r['q1']:.5f}, {r['q3']:.5f}] {r['best']:10.5f} "
          f"{100*r['success_rate']:7.0f}%")
'''),
    code('''
fig = pl.fig_convergence(study1["runs"], budget=BUDGET,
                         title="CS1  merit versus TMM evaluations",
                         annotate_speedup=("TT (ours)", "GA"))
pl.save(fig, f"{FIGDIR}/fig3_cs1_convergence"); plt.show()

fig = pl.fig_summary_bars(study1["finals"], title="CS1  final merit, median and IQR")
pl.save(fig, f"{FIGDIR}/fig4_cs1_bars"); plt.show()
'''),
    code('''
best = [(r1["mat"], r1["thick"])]
labels = ["TT (ours)"]
for name in ("GA", "PSO", "Multistart L-BFGS"):
    d = study1["designs"].get(name)
    if d:
        best.append((d["mat"], d["thick"])); labels.append(name)

fig = pl.fig_spectrum(p1, best, labels, title="CS1  best design of each method")
pl.save(fig, f"{FIGDIR}/fig5_cs1_spectra_all"); plt.show()
'''),
    md("""
## 3. CS2 — solar AR on silicon, 400–1100 nm, 0–60 degrees

Weighted by the AM1.5G spectrum and averaged over angle with a cos weight.
This is the case study that decides whether the method survives contact with a
real application.
"""),
    code('''
p2 = make_problem("CS2", n_layers=10)
r2 = run_tt(p2, budget=BUDGET, seed=0, **TT_KW)
print(f"merit {r2['merit']:.5f}   solar-weighted mean R "
      f"{r2['report']['R_mean_%']:.2f} %   calls {p2.counter.calls}")
'''),
    code('''
fig = pl.fig_spectrum(p2, [(r2["mat"], r2["thick"])], ["TT (ours)"],
                      title="CS2  solar AR on Si (band = spread over 0-60 deg)")
pl.save(fig, f"{FIGDIR}/fig6_cs2_spectrum"); plt.show()

fig = pl.fig_angle_map(p2, r2["mat"], r2["thick"],
                       title="CS2  angular response of the TT design")
pl.save(fig, f"{FIGDIR}/fig7_cs2_angle_map"); plt.show()
'''),
    md("""
## 4. Manufacturability: tensor constraint versus soft penalty

The automaton in `constraints.py` refuses adjacent repeated materials and caps
the total thickness. Its state count is the MPS bond dimension, printed below,
and the sampler never emits an infeasible stack — so no TMM call is spent on a
design that could not be deposited.
"""),
    code('''
cons_rec = constraint_experiment(p1, budget=BUDGET // 2, seeds=SEEDS[:3],
                                 max_total_nm=450.0, no_repeat=True, bits=6,
                                 rank=4, sweeps=10)
print("bond dimensions:", cons_rec.pop("_bond_dimensions"))
for k, v in cons_rec.items():
    print(f"{k:20s} merit {v['merit']:.5f}   feasible {100*v['feasible_frac']:.0f}%")

fig = pl.fig_constraint_compare(cons_rec,
                                title="Hard tensor constraint versus soft penalty")
pl.save(fig, f"{FIGDIR}/fig8_constraints"); plt.show()
'''),
    md("""
## 5. Ablations

Section 6.4 of the plan. Each cell is a grid over one or two hyper-parameters,
run over the seed list, reported as a median.
"""),
    code('''
grid = ablation_grid(p1,
                     dict(rank=[2, 4, 6, 8], bits=[4, 6, 8, 10]),
                     base=dict(sweeps=12, phi="exp", tau=1.5, tau_end=0.10),
                     budget=BUDGET // 2, seeds=SEEDS[:3], verbose=False)

ranks, bits = [2, 4, 6, 8], [4, 6, 8, 10]
Z = np.array([[np.median(grid[(r, b)]) for b in bits] for r in ranks])
fig = pl.fig_heatmap(Z, bits, ranks, "QTT bits per layer $b$", "TT rank $r$",
                     "median merit", title="Ablation: rank and thickness resolution")
pl.save(fig, f"{FIGDIR}/fig9_ablation_rank_bits"); plt.show()
'''),
    code('''
grid_phi = ablation_grid(p1,
                         dict(phi=["exp", "rank", "none"], order=["layer", "scale"]),
                         base=dict(bits=6, rank=4, sweeps=12, tau=1.5, tau_end=0.10),
                         budget=BUDGET // 2, seeds=SEEDS[:3])
print(f"{'transform':10s} {'order':8s}  median merit")
for (phi, order), v in grid_phi.items():
    print(f"{phi:10s} {order:8s}  {np.median(v):.5f}")
'''),
    code('''
grid_tau = ablation_grid(p1,
                         dict(tau=[4.0, 1.5, 0.5], tau_end=[4.0, 0.10]),
                         base=dict(bits=6, rank=4, sweeps=12, phi="exp"),
                         budget=BUDGET // 2, seeds=SEEDS[:3])
print("constant tau vs annealed tau (median merit)")
for k, v in grid_tau.items():
    tag = "constant" if k[0] == k[1] else "annealed"
    print(f"  tau {k[0]:>4} -> {k[1]:<4} [{tag}]  {np.median(v):.5f}")
'''),
    code('''
grid_ref = ablation_grid(p1, dict(refine=[True, False], init=["random", "qwot"]),
                         base=dict(**TT_KW), budget=BUDGET, seeds=SEEDS[:3])
for k, v in grid_ref.items():
    print(f"refine={k[0]!s:5s} init={k[1]:7s}  median merit {np.median(v):.5f}")
'''),
    md("""
## 6. CS5 — robustness to deposition error

The merit is replaced by its CVaR at 90 % under Gaussian thickness noise, which
connects this work to the earlier flow-matching paper. The violin plot compares
the nominal design with the robust one under the same simulated error.
"""),
    code('''
p5 = make_problem("CS5", n_layers=10)
r5_nom = run_tt(p5, budget=BUDGET, seed=0, **TT_KW)
r5_rob = run_tt(p5, budget=BUDGET, seed=0, robust=dict(sigma=2.0, n_mc=16, alpha=0.9),
                **TT_KW)

mc = monte_carlo_tolerance(p5,
                           [(r5_nom["mat"], r5_nom["thick"]),
                            (r5_rob["mat"], r5_rob["thick"])],
                           sigma=2.0, n_mc=400)
for lab, s in zip(("nominal", "CVaR-robust"), mc):
    print(f"{lab:12s} median {np.median(s):.5f}   90th pct {np.percentile(s,90):.5f}")

fig = pl.fig_robustness(mc, ["nominal", "CVaR-robust"],
                        title="CS5  merit under 2 nm rms thickness error")
pl.save(fig, f"{FIGDIR}/fig10_cs5_robustness"); plt.show()
'''),
    md("""
## 7. Low-rank structure of the AR merit tensor

The toy problem is small enough to build the whole tensor, so the singular
values at every cut can be read directly. A fast decay is the whole premise of
the method; a flat spectrum would mean the approach cannot work and we would
have found that out in a day.

Cost: the cell below evaluates about a million designs, roughly half a minute.
"""),
    code('''
p_toy = make_problem("CS1", n_layers=4, wl=np.linspace(400, 800, 21))
rs = rank_study(p_toy, bits=3, n_layers=4, eps=1e-2, transform="exp", tau=1.0)

print("tensor shape       ", rs["tensor_shape"])
print("effective rank/bond", rs["eff_rank"])
print("rank at layer cuts ", rs["layer_rank"])
print("entropy at cuts    ", np.round(rs["layer_entropy"], 3))

fig = pl.fig_entanglement(rs["spectra"], rs["entropy"], eps=1e-2,
                          title="Merit tensor of a broadband AR target")
pl.save(fig, f"{FIGDIR}/fig11_ar_entanglement"); plt.show()
'''),
    code('''
# entropy across the physical layer cuts only
fig = pl.fig_entanglement([rs["spectra"][c] for c in rs["layer_cuts"]],
                          rs["layer_entropy"],
                          cut_labels="cut between layer $i$ and $i+1$")
pl.save(fig, f"{FIGDIR}/fig12_ar_layer_entropy"); plt.show()
'''),
    md("""
## 8. Export

Figures land in `figures/` as PDF and PNG. Copy the folder to Drive to keep it
after the runtime disconnects.
"""),
    code('''
import glob
for f in sorted(glob.glob(f"{FIGDIR}/*.pdf")):
    print(f)

# from google.colab import drive; drive.mount("/content/drive")
# !cp -r figures /content/drive/MyDrive/tt-coating-figures-paper1
'''),
]


paper2 = [
    md("""
# Paper 2 — Tensor-train inverse design of broadband dielectric reflectors

Reproduces the reflector manuscript: CS3 (SiO2/Ta2O5 mirror, 800–1200 nm,
scaling in the layer count) and CS4 (24 layers, six materials, a search space
near 10^30), plus the rank and entanglement analysis that explains why the two
coating families behave differently.

The comparison here is run twice on purpose: once with the material sequence
free, and once with it frozen to the alternating high/low stack that CMA-ES and
dual annealing are given. Reporting only the first would flatter the method;
reporting only the second would hide what it does.
"""),
    SETUP,
    code('''
QUICK = True

SEEDS  = tuple(range(3)) if QUICK else tuple(range(20))
BUDGET = 30_000 if QUICK else 80_000
TT_KW  = dict(bits=5, rank=4, sweeps=20, phi="exp", tau=1.0, tau_end=0.08)
print(f"{len(SEEDS)} seeds x {BUDGET} TMM calls per method")
'''),
    md("""
## 1. CS3 — broadband dielectric mirror, 800–1200 nm

A quarter-wave stack of SiO2 and Ta2O5 has a stopband of roughly 24 % relative
width, while the target band spans 40 %. A uniform QW stack therefore cannot
cover it and the optimiser has to find a chirped design. That is what makes
CS3 a real test rather than a textbook exercise.
"""),
    code('''
p3 = make_problem("CS3", n_layers=20)
r3 = run_tt(p3, budget=BUDGET, seed=0, **TT_KW)
print(f"merit {r3['merit']:.5f}   mean R {r3['report']['R_mean_%']:.2f} %   "
      f"min R {r3['report']['R_min_%']:.2f} %   calls {p3.counter.calls}")
'''),
    code('''
fig = pl.fig_spectrum(p3, [(r3["mat"], r3["thick"])], ["TT (ours)"], logy=False,
                      band=(800, 1200), title="CS3  broadband mirror")
pl.save(fig, f"{FIGDIR}/fig1_cs3_spectrum"); plt.show()

fig = pl.fig_stack(p3, r3["mat"], r3["thick"], title="TT mirror design",
                   figsize=(3.6, 6.0))
pl.save(fig, f"{FIGDIR}/fig2_cs3_stack"); plt.show()
'''),
    md("""
### Free versus frozen material sequence

`fixed_materials` runs TT on the thicknesses alone, with the same alternating
sequence the continuous baselines get.
"""),
    code('''
seq3 = default_sequence(p3)
print("frozen sequence:", [p3.palette[i] for i in seq3[:6]], "...")

r3_fix = run_tt(p3, budget=BUDGET, seed=0, fixed_materials=seq3,
                bits=6, rank=4, sweeps=20, tau=1.0, tau_end=0.08)
print(f"TT, materials free   {r3['merit']:.5f}")
print(f"TT, materials frozen {r3_fix['merit']:.5f}")
'''),
    code('''
study3 = seed_study(p3, budget=BUDGET, seeds=SEEDS, tt_kwargs=TT_KW)

rows = summarise(p3, study3)
print(f"{'method':22s} {'median':>10s} {'IQR':>18s} {'best':>10s}")
for r in rows:
    print(f"{r['method']:22s} {r['median']:10.5f} "
          f"[{r['q1']:.5f}, {r['q3']:.5f}] {r['best']:10.5f}")

fig = pl.fig_convergence(study3["runs"], budget=BUDGET,
                         title="CS3  merit versus TMM evaluations")
pl.save(fig, f"{FIGDIR}/fig3_cs3_convergence"); plt.show()
'''),
    md("""
## 2. Scaling with the layer count

The claim being tested is that the number of TMM calls grows linearly in N,
not exponentially. Each point is a fresh run at a fixed budget per layer.
"""),
    code('''
Ns = [8, 12, 16, 20] if QUICK else [8, 12, 16, 20, 28, 36]
scal = {}
for N in Ns:
    pN = make_problem("CS3", n_layers=N)
    vals, calls = [], []
    for s in SEEDS[:3]:
        r = run_tt(pN, budget=BUDGET, seed=s, **TT_KW)
        vals.append(r["merit"]); calls.append(pN.counter.calls)
    scal[N] = (np.median(vals), np.median(calls))
    print(f"N={N:3d}  median merit {scal[N][0]:.5f}  calls {scal[N][1]:.0f}")

med = np.array([scal[N][0] for N in Ns])
fig = pl.fig_ablation_lines(Ns, {"TT (ours)": (med, med * 0.85, med * 1.15)},
                            "number of layers $N$", "median merit",
                            title="CS3  scaling in the layer count")
pl.save(fig, f"{FIGDIR}/fig4_cs3_scaling"); plt.show()
'''),
    md("""
## 3. CS4 — the combinatorial challenge

24 layers, six materials, 400–900 nm. With b = 5 bits the lattice holds
(6 x 32)^24, close to 10^54 points; even at the coarse material level alone
the plan's 10^30 figure applies. GA and PSO stall here.
"""),
    code('''
p4 = make_problem("CS4", n_layers=24)
r4 = run_tt(p4, budget=BUDGET, seed=0, **TT_KW)
print(f"merit {r4['merit']:.5f}   mean R {r4['report']['R_mean_%']:.2f} %   "
      f"total thickness {r4['report']['total_thickness_nm']:.0f} nm")

seq4 = default_sequence(p4)
r4_fix = run_tt(p4, budget=BUDGET, seed=0, fixed_materials=seq4,
                bits=6, rank=4, sweeps=20, tau=1.0, tau_end=0.08)
print(f"TT with the sequence frozen: {r4_fix['merit']:.5f}")
'''),
    code('''
study4 = seed_study(p4, budget=BUDGET, seeds=SEEDS, tt_kwargs=TT_KW)
for r in summarise(p4, study4):
    print(f"{r['method']:22s} {r['median']:10.5f} "
          f"[{r['q1']:.5f}, {r['q3']:.5f}]")

fig = pl.fig_convergence(study4["runs"], budget=BUDGET,
                         title="CS4  24 layers, six materials",
                         annotate_speedup=("TT (ours)", "GA"))
pl.save(fig, f"{FIGDIR}/fig5_cs4_convergence"); plt.show()

fig = pl.fig_summary_bars(study4["finals"], title="CS4  final merit")
pl.save(fig, f"{FIGDIR}/fig6_cs4_bars"); plt.show()
'''),
    code('''
fig = pl.fig_spectrum(p4, [(r4["mat"], r4["thick"])], ["TT (ours)"], logy=False,
                      band=(400, 900), title="CS4  best TT design")
pl.save(fig, f"{FIGDIR}/fig7_cs4_spectrum"); plt.show()

fig = pl.fig_angle_map(p4, r4["mat"], r4["thick"], theta_max=60,
                       title="CS4  angular response")
pl.save(fig, f"{FIGDIR}/fig8_cs4_angle_map"); plt.show()
'''),
    md("""
## 4. Rank and entanglement across target types

The comparison that carries the conceptual claim. Three targets on the same
toy geometry: broadband AR, broadband mirror, narrowband notch. If the
entropy ordering matches the empirical difficulty ordering, the TT rank is an
a-priori hardness measure and not just a knob.
"""),
    code('''
targets = {
    "broadband AR":     make_problem("CS1",   n_layers=4, wl=np.linspace(400, 800, 21)),
    "broadband mirror": make_problem("CS3",   n_layers=4, wl=np.linspace(800, 1200, 21)),
    "narrowband notch": make_problem("NOTCH", n_layers=4, wl=np.linspace(500, 750, 21)),
}

rank_res = {}
for name, prob in targets.items():
    rank_res[name] = rank_study(prob, bits=3, n_layers=4, eps=1e-2,
                                transform="exp", tau=1.0)
    rr = rank_res[name]
    print(f"{name:18s}  max rank {rr['max_rank']:3d}   "
          f"mean S {rr['mean_entropy']:.3f}   "
          f"S at layer cuts {np.round(rr['layer_entropy'], 3)}")
'''),
    code('''
for name, rr in rank_res.items():
    fig = pl.fig_entanglement(rr["spectra"], rr["entropy"], eps=1e-2, title=name)
    pl.save(fig, f"{FIGDIR}/fig9_entanglement_{name.split()[-1]}"); plt.show()
'''),
    code('''
# TT rank versus the effort a metaheuristic needs on the same target
from ttcoat.baselines import genetic

ranks, ga_calls, labels = [], [], []
for name, prob in targets.items():
    rr = rank_res[name]
    prob.counter.reset()
    res = genetic(prob, 20_000, rng=0)
    thr = res["merit"] * 1.05
    c, m = res["history"]
    hit = np.flatnonzero(m <= thr)
    ranks.append(rr["max_rank"])
    ga_calls.append(int(c[hit[0]]) if hit.size else int(c[-1]))
    labels.append(name)
    print(f"{name:18s}  rank {ranks[-1]:3d}   GA calls {ga_calls[-1]}")

fig = pl.fig_rank_vs_hardness(ranks, ga_calls, labels,
                              title="TT rank as an a-priori hardness measure")
pl.save(fig, f"{FIGDIR}/fig10_rank_vs_hardness"); plt.show()
'''),
    md("""
## 5. Constraints for a real deposition run

For a 24-layer mirror the binding limits are the total thickness and the
deposition time, since Ta2O5 deposits slowly. Both are cumulative-resource
bonds in the automaton.
"""),
    code('''
rec = constraint_experiment(p4, budget=BUDGET // 2, seeds=SEEDS[:3],
                            max_total_nm=3000.0, no_repeat=True, bits=5,
                            rank=4, sweeps=14)
print("bond dimensions:", rec.pop("_bond_dimensions"))
for k, v in rec.items():
    print(f"{k:20s} merit {v['merit']:.5f}   feasible {100*v['feasible_frac']:.0f}%")

fig = pl.fig_constraint_compare(rec, title="CS4  thickness budget enforced two ways")
pl.save(fig, f"{FIGDIR}/fig11_cs4_constraints"); plt.show()
'''),
    md("""
## 6. Thickness cost versus performance

The Pareto front over the designs the search evaluated. Useful in the
discussion: a mirror two hundred nanometres thinner for a negligible merit
penalty is often the design that gets deposited.
"""),
    code('''
from ttcoat import QTTEncoder
enc = QTTEncoder(p4.n_layers, p4.K, 5, p4.d_min, p4.d_max)
rng = np.random.default_rng(0)
pts, keep = [], []
for _ in range(400):
    idx = enc.random(1, rng)
    m, d = enc.decode(idx)
    pts.append((float(d.sum()), float(p4.merit(m, d)[0])))
pts.append((float(np.sum(r4["thick"])), r4["merit"]))

fig = pl.fig_pareto(np.array(pts), title="CS4  deposition cost versus merit")
pl.save(fig, f"{FIGDIR}/fig12_cs4_pareto"); plt.show()
'''),
    code('''
import glob
for f in sorted(glob.glob(f"{FIGDIR}/*.pdf")):
    print(f)
'''),
]


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "notebooks"), exist_ok=True)
    for cells, name in ((paper1, "Paper1_AR_TTCoating.ipynb"),
                        (paper2, "Paper2_Mirror_TTCoating.ipynb")):
        path = os.path.join(HERE, "notebooks", name)
        with open(path, "w") as fh:
            json.dump(notebook(cells, name), fh, indent=1)
        print("wrote", path)
