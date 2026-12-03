# tt-coating

Tensor-train inverse design of multilayer optical coatings. No training, no
dataset, no GPU: the merit function is a high-order tensor, TT-cross with
maxvol reconstructs its low-rank structure, and the minimum falls out with a
number of TMM calls that grows linearly in the layer count.

The repository supports two manuscripts drawn from the same code:

| notebook | case studies | what it argues |
|---|---|---|
| `notebooks/Paper1_AR_TTCoating.ipynb` | CS1, CS2, CS5 | broadband and solar anti-reflection coatings; sample efficiency against six baselines; hard manufacturability constraints; CVaR robustness |
| `notebooks/Paper2_Mirror_TTCoating.ipynb` | CS3, CS4 | broadband dielectric reflectors; scaling in N; the 24-layer, six-material problem; TT rank as a hardness measure across target types |

## Quick start

In Colab, upload or clone the folder, open either notebook, and run all cells.
The first cell adds the repo to `sys.path` and installs `cma` if it is missing.
Everything else is numpy, scipy and matplotlib.

Locally:

```bash
pip install -r requirements.txt
python -m pytest tests -q
python tools/reproduce.py --paper ar --quick        # ~1 minute
python tools/reproduce.py --paper ar --seeds 20 --budget 40000
python tools/reproduce.py --paper mirror --seeds 20 --budget 80000
```

Minimal use:

```python
from ttcoat import make_problem, run_tt, plotting as pl
pl.use_style()

p = make_problem("CS1", n_layers=8)          # broadband AR on BK7, 400-800 nm
r = run_tt(p, budget=40_000, bits=7, rank=4, sweeps=14)

print(r["merit"], r["report"])
pl.fig_spectrum(p, [(r["mat"], r["thick"])], ["TT (ours)"])
```

## Layout

```
ttcoat/
  materials.py     Sellmeier and Cauchy dispersion, absorbing tails, a void material
  tmm.py           batched transfer matrix (Macleod convention, N = n - ik)
  merit.py         CoatingProblem, targets, AM1.5G weighting, CVaR merit, CS1-CS5
  encoding.py      QTT encoding, layer-major and scale-major orderings
  constraints.py   feasibility automaton = MPS, plus a soft-penalty baseline
  maxvol.py        Goreinov maximum-volume row selection
  ttopt.py         TT-cross sweeps, objective transform, temperature annealing
  entanglement.py  full tensor, cut spectra, entropy, TT-SVD ranks
  refine.py        L-BFGS-B polishing with batched central differences
  baselines.py     random, GA, PSO, sep-CMA-ES, dual annealing, multistart L-BFGS
  plotting.py      the shared figure style and every manuscript figure
  experiments.py   run_tt, seed_study, ablation_grid, rank_study, and friends
tools/             notebook builder, smoke test, one-command reproduction
tests/             17 unit tests, about two seconds
```

## How the pieces fit

**Encoding.** A design is a material index and a thickness per layer. The
thickness is written in `b` bits, so the tensor has order `N(1+b)` with modes
of size `K` or 2. `QTTEncoder` maps between multi-indices and designs, in
either mode ordering.

**Search.** `TTOpt` sweeps left and right along the train. At each core it
evaluates the fibre spanned by the current left and right index sets, applies
a monotone transform Φ that sharpens the low region, takes a QR, and picks the
next index set with maxvol. It never builds the tensor. The transform matters:
in the ablation, exponential beats rank-based beats no transform, and a low
rank beats a high one at a fixed budget.

**Constraints.** `FeasibilityMPS` is a finite automaton over the modes. Its
reachable-state count is the MPS bond dimension. The thickness-budget bond is
exact rather than bucketed, because the total thickness is `N·d_min` plus an
integer multiple of the lattice step, so the state can carry that integer. Its
`sample` method draws only feasible designs, so no TMM call is spent on a stack
that could not be deposited. `soft_penalty` provides the comparison arm.

**Refinement.** `refine_thickness` polishes off-lattice with L-BFGS-B. The
gradient is a batched central difference: all `2N` perturbed designs go through
one vectorised TMM call, and every one of them is counted in the budget.

**Budget accounting.** `TMMCounter` counts evaluated *designs*, not Python
calls. Every comparison in both papers is made at an equal number of TMM
evaluations; wall-clock comparisons are reported separately and never used to
support a claim.

## Results worth knowing before you write

Numbers below come from the smoke runs in this repository, not from the full
20-seed settings. Regenerate them before quoting anything.

**Physics.** The bare interface and the quarter-wave layer match closed-form
Fresnel to about 1e-16; oblique s and p match; R + T = 1 for lossless stacks.

**CS1, 8 layers, 15 000 TMM calls.** TT reaches a merit near 0.004 where GA
reaches 0.015, random search 0.022 and PSO 0.047.

**Reflectors.** With the material sequence free, TT is far ahead of GA and PSO.
With the sequence frozen to the alternating high/low stack, CMA-ES and dual
annealing become competitive and sometimes better, so both papers report both
settings. `run_tt(..., fixed_materials=seq)` runs TT under the same freeze; on
CS4 it lands near 0.046 against 0.045 for dual annealing and 0.053 for CMA-ES.

**Rank across targets** (4 layers, 3 bits, full tensor, 1 % accuracy):

| target | max effective rank | mean entropy |
|---|---|---|
| broadband mirror | 10 | 0.064 |
| broadband AR | 23 | 0.145 |
| narrowband notch | 30 | 0.317 |

That ordering is the conceptual result. The mirror's low entropy says the
material choices are nearly decoupled, which is exactly why freezing the
alternating sequence is such a strong prior there and why the same trick buys
much less on an AR target.

**Constraints.** On CS1 with a 450 nm thickness cap and no repeated adjacent
materials, the tensor constraint returned feasible designs in every run; the
soft penalty returned feasible designs in a third of them, with a worse merit.

## Reproducibility checklist

Seeds are explicit arguments everywhere. The dispersion coefficients and their
references are in `materials.py`. `tools/reproduce.py` regenerates every figure
and writes the summary tables as JSON. Report medians and IQRs over at least
twenty seeds, state the evaluation budget in every table, and record the
hardware, since the wall-clock claim is part of the argument.

## Licence

MIT. See `LICENSE`.
