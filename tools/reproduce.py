#!/usr/bin/env python
"""Reproduce the figures of either manuscript from the command line.

    python tools/reproduce.py --paper ar     --quick
    python tools/reproduce.py --paper mirror --seeds 20 --budget 80000

Every figure written by this script is also produced by the matching notebook;
the script exists so a reviewer can regenerate the whole set with one command.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ttcoat import (constraint_experiment, make_problem, monte_carlo_tolerance,
                    plotting as pl, rank_study, run_tt, seed_study, summarise)
from ttcoat.baselines import default_sequence


def _write_table(rows, path):
    with open(path, "w") as fh:
        json.dump(rows, fh, indent=2)
    print("wrote", path)


def paper_ar(out, seeds, budget):
    tt_kw = dict(bits=7, rank=4, sweeps=14, phi="exp", tau=1.5, tau_end=0.10)

    p1 = make_problem("CS1", n_layers=8)
    r1 = run_tt(p1, budget=budget, seed=0, **tt_kw)
    pl.save(pl.fig_spectrum(p1, [(r1["mat"], r1["thick"])], ["TT (ours)"],
                            title="CS1  broadband AR on BK7",
                            inset={"xlim": (450, 650),
                                   "rect": [0.34, 0.60, 0.42, 0.36]}),
            f"{out}/fig1_cs1_spectrum")
    pl.save(pl.fig_stack(p1, r1["mat"], r1["thick"], title="TT-cross design"),
            f"{out}/fig2_cs1_stack")
    pl.save(pl.fig_index_profile(p1, r1["mat"], r1["thick"]),
            f"{out}/fig2b_cs1_index")

    st = seed_study(p1, budget=budget, seeds=seeds, tt_kwargs=tt_kw)
    _write_table(summarise(p1, st), f"{out}/table_cs1.json")
    pl.save(pl.fig_convergence(st["runs"], budget=budget,
                               title="CS1  merit versus TMM evaluations",
                               annotate_speedup=("TT (ours)", "GA")),
            f"{out}/fig3_cs1_convergence")
    pl.save(pl.fig_summary_bars(st["finals"], title="CS1  final merit"),
            f"{out}/fig4_cs1_bars")

    p2 = make_problem("CS2", n_layers=10)
    r2 = run_tt(p2, budget=budget, seed=0, **tt_kw)
    pl.save(pl.fig_spectrum(p2, [(r2["mat"], r2["thick"])], ["TT (ours)"],
                            title="CS2  solar AR on Si"),
            f"{out}/fig6_cs2_spectrum")
    pl.save(pl.fig_angle_map(p2, r2["mat"], r2["thick"],
                             title="CS2  angular response"),
            f"{out}/fig7_cs2_angle_map")

    rec = constraint_experiment(p1, budget=budget // 2, seeds=seeds[:5],
                                max_total_nm=450.0, no_repeat=True, bits=6,
                                rank=4, sweeps=10)
    bonds = rec.pop("_bond_dimensions")
    _write_table({"bond_dimensions": bonds, **rec}, f"{out}/table_constraints.json")
    pl.save(pl.fig_constraint_compare(rec), f"{out}/fig8_constraints")

    p5 = make_problem("CS5", n_layers=10)
    nom = run_tt(p5, budget=budget, seed=0, **tt_kw)
    rob = run_tt(p5, budget=budget, seed=0,
                 robust=dict(sigma=2.0, n_mc=16, alpha=0.9), **tt_kw)
    mc = monte_carlo_tolerance(p5, [(nom["mat"], nom["thick"]),
                                    (rob["mat"], rob["thick"])], sigma=2.0)
    pl.save(pl.fig_robustness(mc, ["nominal", "CVaR-robust"],
                              title="CS5  2 nm rms thickness error"),
            f"{out}/fig10_cs5_robustness")

    toy = make_problem("CS1", n_layers=4, wl=np.linspace(400, 800, 21))
    rs = rank_study(toy, bits=3, n_layers=4, eps=1e-2)
    pl.save(pl.fig_entanglement(rs["spectra"], rs["entropy"],
                                title="Merit tensor of a broadband AR target"),
            f"{out}/fig11_ar_entanglement")


def paper_mirror(out, seeds, budget):
    tt_kw = dict(bits=5, rank=4, sweeps=20, phi="exp", tau=1.0, tau_end=0.08)

    p3 = make_problem("CS3", n_layers=20)
    r3 = run_tt(p3, budget=budget, seed=0, **tt_kw)
    pl.save(pl.fig_spectrum(p3, [(r3["mat"], r3["thick"])], ["TT (ours)"],
                            logy=False, band=(800, 1200),
                            title="CS3  broadband mirror"),
            f"{out}/fig1_cs3_spectrum")
    pl.save(pl.fig_stack(p3, r3["mat"], r3["thick"], figsize=(3.6, 6.0),
                         title="TT mirror design"),
            f"{out}/fig2_cs3_stack")

    st3 = seed_study(p3, budget=budget, seeds=seeds, tt_kwargs=tt_kw)
    _write_table(summarise(p3, st3), f"{out}/table_cs3.json")
    pl.save(pl.fig_convergence(st3["runs"], budget=budget, title="CS3"),
            f"{out}/fig3_cs3_convergence")

    p4 = make_problem("CS4", n_layers=24)
    r4 = run_tt(p4, budget=budget, seed=0, **tt_kw)
    r4f = run_tt(p4, budget=budget, seed=0, bits=6, rank=4, sweeps=20,
                 tau=1.0, tau_end=0.08,
                 fixed_materials=default_sequence(p4))
    print(f"CS4 free {r4['merit']:.5f}  frozen sequence {r4f['merit']:.5f}")

    st4 = seed_study(p4, budget=budget, seeds=seeds, tt_kwargs=tt_kw)
    _write_table(summarise(p4, st4), f"{out}/table_cs4.json")
    pl.save(pl.fig_convergence(st4["runs"], budget=budget,
                               title="CS4  24 layers, six materials",
                               annotate_speedup=("TT (ours)", "GA")),
            f"{out}/fig5_cs4_convergence")
    pl.save(pl.fig_summary_bars(st4["finals"], title="CS4  final merit"),
            f"{out}/fig6_cs4_bars")
    pl.save(pl.fig_spectrum(p4, [(r4["mat"], r4["thick"])], ["TT (ours)"],
                            logy=False, band=(400, 900), title="CS4"),
            f"{out}/fig7_cs4_spectrum")
    pl.save(pl.fig_angle_map(p4, r4["mat"], r4["thick"], theta_max=60,
                             title="CS4  angular response"),
            f"{out}/fig8_cs4_angle_map")

    targets = {
        "AR": make_problem("CS1", n_layers=4, wl=np.linspace(400, 800, 21)),
        "mirror": make_problem("CS3", n_layers=4, wl=np.linspace(800, 1200, 21)),
        "notch": make_problem("NOTCH", n_layers=4, wl=np.linspace(500, 750, 21)),
    }
    summary = {}
    for name, prob in targets.items():
        rr = rank_study(prob, bits=3, n_layers=4, eps=1e-2)
        summary[name] = dict(max_rank=rr["max_rank"],
                             mean_entropy=rr["mean_entropy"],
                             layer_entropy=[float(v) for v in rr["layer_entropy"]])
        pl.save(pl.fig_entanglement(rr["spectra"], rr["entropy"], title=name),
                f"{out}/fig9_entanglement_{name}")
        print(f"{name:8s} max rank {rr['max_rank']:3d}  mean S {rr['mean_entropy']:.3f}")
    _write_table(summary, f"{out}/table_rank_by_target.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", choices=("ar", "mirror"), required=True)
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    n_seed = a.seeds or (3 if a.quick else 20)
    budget = a.budget or (10_000 if a.quick else
                          (40_000 if a.paper == "ar" else 80_000))
    out = a.out or f"figures/{a.paper}"
    os.makedirs(out, exist_ok=True)
    pl.use_style()

    t0 = time.time()
    (paper_ar if a.paper == "ar" else paper_mirror)(out, tuple(range(n_seed)), budget)
    print(f"done in {time.time() - t0:.0f} s; figures in {out}/")


if __name__ == "__main__":
    main()
