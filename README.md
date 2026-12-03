# tt-coating-benchmark

Code and data for:

> E. Ghapanvari, *Benchmarking tensor-train cross and other global optimizers
> against sequence enumeration with multistart refinement for process-constrained
> antireflection coating design*, Scientific Reports (under review).
>
> Archived release (v2.0.0): https://doi.org/10.5281/zenodo.23689679

Broadband (400–800 nm) antireflection coatings on BK7 are designed with
**measured thin-film optical constants** and **process-consistent material
palettes** (e-beam evaporation `EB`, magnetron sputtering `MS`; at most two
coating materials per stack). Enumeration of all admissible layer
sequences (exhaustive over sequences, multistart over thicknesses), a needle-type synthesis, a tensor-train (TT) cross optimizer with an
exact constraint automaton, and tolerance-aware (CVaR) design with several
optimizers are compared at equal cost in transfer-matrix (TMM) evaluations.

## Requirements
Python ≥ 3.10, `numpy`, `scipy`, `matplotlib`, `cma` (see `requirements.txt`).
Tested with Python 3.12.3, NumPy 2.4.4, SciPy 1.17.1, pycma 4.5.0, Matplotlib 3.10.8.

```bash
pip install -r requirements.txt
python -m pytest tests -q
```

## Reproducing the article (single CPU core)

| step | command | time |
|---|---|---|
| exhaustive enumeration | `python tools/revision_runs.py ref EB` / `... ref MS` | ~2 min / ~1 min |
| 64-start refinement of top pairs | `python tools/ref_plus.py EB` / `MS` | ~2 min / ~1 min |
| needle-type synthesis | `python tools/revision_runs.py needle EB` / `MS` | ~1 min |
| TT-cross, 20 runs | `python tools/revision_runs.py tt EB` / `MS` | ~5 min each |
| exact constraint vs penalty | `python tools/revision_runs.py pen EB` | ~5 min |
| CVaR study | `python tools/cvar_study.py EB 0 5` / `MS 0 6` | ~4 min per run |
| rank analysis | `python tools/rank_real.py` | ~2 min |
| summary table | `python tools/summarise_revision.py` → `results/SUMMARY.md` | seconds |
| figures | `python tools/make_pub_figures.py` → `paper/Fig1–6` | ~1 min |

All raw results used in the article are included in `results/`. The final tables of the article (20 runs per method, starting designs, warm starts, estimator accuracy) are in `results/rev2/SUMMARY_REV2.md`; `results/SUMMARY.md` summarises the first set of runs (5 and 6 CVaR seeds).

## Layout
- `ttcoat/tmm.py` – batched transfer-matrix solver (Macleod convention, N = n − ik)
- `ttcoat/films.py`, `ttcoat/data/` – measured film n,k (refractiveindex.info, CC0; files unchanged)
- `ttcoat/constraints_matset.py` – automaton: ≤2 materials, no repeats, cap only as layer 1
- `ttcoat/constraints.py` – automaton with total-thickness budget; soft penalty
- `ttcoat/needle.py` – needle-type synthesis (simplified; not OptiLayer)
- `ttcoat/ttopt.py`, `ttcoat/maxvol.py`, `ttcoat/encoding.py` – QTT encoding and TT-cross
- `tools/` – experiment, summary and figure scripts
- `REVISION_NOTES.md` – corrections made during the study (penalty arm, cost accounting)

## Note on legacy files
`tools/reproduce.py`, the notebooks and `docs_legacy_README.md` belong to an
earlier version of this project that used idealised dispersion models and
unrestricted material palettes. They are kept for transparency and are **not**
used for any result in the article.

## Licence
Code: MIT. Film data: CC0 (refractiveindex.info database).

## Further experiments (v2.0)

| step | command | time |
|---|---|---|
| CVaR study, 20 seeds per palette | `python tools/cvar_study.py EB 0 20` / `... MS 0 20` | ~75 s per seed |
| NM from start designs of different provenance | `python tools/cvar_nm_starts.py EB 0 10` / `... MS 0 10` | ~45 s per seed |
| warm-started CMA-ES / dual annealing | `python tools/cvar_warm.py EB 0 10` / `... MS 0 10` | ~32 s per seed |
| accuracy of the 32-draw CVaR estimate | `python tools/cvar_estimator.py` | ~6 min |
| admissibility audit of all stored designs | `python tools/audit_admissible.py` | seconds |
| aggregate tables | `python tools/summarise_rev2.py` | seconds |
| flowchart figure | `python tools/make_flowcharts.py` | seconds |

Scripts skip seeds already on disk, so interrupted runs can be restarted.
Results are in `results/rev2/` (`SUMMARY_REV2.md`). The 30 MB cache of the
estimator study (`results/rev2/est_cache_*`) is not shipped and is regenerated.
