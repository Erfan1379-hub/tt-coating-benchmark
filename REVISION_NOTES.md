# Revision work (Sept 2026) — what changed and what was found

## Code changes
- `ttcoat/films.py`: measured thin-film n,k (refractiveindex.info, CC0) for two
  process-consistent palettes: EB (e-beam/IAD) and MS (magnetron sputtering).
  Source files vendored unchanged in `ttcoat/data/`.
- `ttcoat/constraints_matset.py`: automaton for "at most M distinct materials,
  no repeats, optional cap material only as outermost layer".
- `ttcoat/needle.py`: independent needle + thickness-scanned starts baseline
  (not OptiLayer; weaker than the exhaustive reference on EB).
- `ttcoat/experiments.py`: FIXED the soft-penalty arm of
  `constraint_experiment` (previously the penalty was never applied: it was an
  unconstrained run). Added `penalty=` hook and `run_tt_restart`.
- `ttcoat/maxvol.py`: guard against overflow on rank-deficient fibres.

## Pitfall found
TTOpt counts designs, not TMM evaluations. With a robust (Monte-Carlo) merit
each design costs n_mc TMMs. `tools/cvar_study.py` converts to TMMs; any older
comparison that mixes the two counts is invalid.

## Scripts
- `tools/revision_runs.py ref|tt|needle|pen <EB|MS>`
- `tools/ref_plus.py <EB|MS>` (64-start L-BFGS on top-3 pairs)
- `tools/cvar_study.py <EB|MS> seed_from seed_to`
- `tools/rank_real.py`
- `tools/summarise_revision.py` -> `results/SUMMARY.md`

## Findings: see results/SUMMARY.md
