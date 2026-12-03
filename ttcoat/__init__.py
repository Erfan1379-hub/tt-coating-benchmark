"""ttcoat - tensor-train inverse design of multilayer optical coatings.

Training-free, dataset-free, CPU-only. Import the pieces you need:

    from ttcoat import make_problem, run_tt, plotting as pl
    pl.use_style()
    p = make_problem("CS1", n_layers=8)
    r = run_tt(p, budget=20_000)
    pl.fig_spectrum(p, [(r["mat"], r["thick"])], ["TT (ours)"])
"""

from . import (baselines, constraints, encoding, entanglement, experiments,
               materials, merit, plotting, refine, tmm, ttopt)
from .constraints import FeasibilityMPS
from .encoding import QTTEncoder
from .experiments import (ablation_grid, constraint_experiment,
                          monte_carlo_tolerance, rank_study, run_tt,
                          seed_study, summarise)
from .merit import CASE_STUDIES, CoatingProblem, make_problem
from .ttopt import TTOpt

__version__ = "1.0.0"

__all__ = [
    "materials", "tmm", "merit", "encoding", "constraints", "maxvol", "ttopt",
    "entanglement", "refine", "baselines", "plotting", "experiments",
    "CoatingProblem", "make_problem", "CASE_STUDIES", "QTTEncoder",
    "FeasibilityMPS", "TTOpt", "run_tt", "seed_study", "ablation_grid",
    "rank_study", "constraint_experiment", "monte_carlo_tolerance",
    "summarise", "__version__",
]
