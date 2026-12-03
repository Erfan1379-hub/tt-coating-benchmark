"""Design problems and merit functions.

A `CoatingProblem` bundles everything that defines one case study: the
material palette, the number of layers, the thickness range, the spectral and
angular grids, the target reflectance, and the norm used to compare against
it. It exposes one hot method, `merit(mat_idx, thick)`, which takes a *batch*
of designs and returns a vector of merit values.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import materials as mt
from .tmm import TMMCounter, rt

__all__ = ["CoatingProblem", "AM15G", "make_problem", "CASE_STUDIES"]


# Coarse AM1.5G global irradiance (W m^-2 nm^-1) on a 25 nm grid, 300-1300 nm.
# Used only as a spectral weight, so a coarse grid is enough.
_AM15_WL = np.arange(300.0, 1301.0, 25.0)
_AM15_IR = np.array([
    0.000, 0.033, 0.416, 0.586, 0.756, 1.020, 1.152, 1.194, 1.276, 1.510,
    1.556, 1.510, 1.526, 1.492, 1.464, 1.440, 1.396, 1.346, 1.318, 1.270,
    1.234, 1.180, 1.132, 1.092, 1.052, 0.996, 0.920, 0.860, 0.808, 0.756,
    0.706, 0.630, 0.502, 0.320, 0.190, 0.470, 0.646, 0.640, 0.612, 0.590,
    0.566,
])


def AM15G(wl_nm):
    """Interpolated AM1.5G irradiance, normalised to unit mean."""
    w = np.interp(wl_nm, _AM15_WL, _AM15_IR)
    return w / w.mean()


@dataclass
class CoatingProblem:
    name: str
    palette: list                       # material names, index 0..K-1
    n_layers: int
    wl: np.ndarray                      # nm
    angles: np.ndarray = field(default_factory=lambda: np.array([0.0]))
    target: str = "AR"                  # 'AR', 'mirror', 'notch', 'custom'
    d_min: float = 5.0
    d_max: float = 250.0
    p_norm: float = 2.0                 # 2 or np.inf
    pol: str = "avg"
    incident: str = "AIR"
    substrate: str = "BK7"
    weights: str = "uniform"            # 'uniform' or 'solar'
    target_curve: np.ndarray | None = None
    notch_band: tuple = (600.0, 650.0)
    counter: TMMCounter = field(default_factory=TMMCounter)
    chunk: int = 4096

    def __post_init__(self):
        self.wl = np.atleast_1d(np.asarray(self.wl, float))
        self.angles = np.atleast_1d(np.asarray(self.angles, float))
        self.K = len(self.palette)
        # pre-evaluate dispersion once: (K, W)
        self.n_pal = mt.material_stack(self.palette, self.wl)
        self.n_inc = mt.get(self.incident)(self.wl)
        self.n_sub = mt.get(self.substrate)(self.wl)

        w = AM15G(self.wl) if self.weights == "solar" else np.ones_like(self.wl)
        self.w_spec = w / w.sum()
        # cos-weighted angular average, the physically sensible choice
        aw = np.cos(self.angles)
        self.w_ang = aw / aw.sum()

        if self.target_curve is not None:
            self.R_tgt = np.asarray(self.target_curve, float)
        elif self.target == "AR":
            self.R_tgt = np.zeros_like(self.wl)
        elif self.target == "mirror":
            self.R_tgt = np.ones_like(self.wl)
        elif self.target == "notch":
            lo, hi = self.notch_band
            self.R_tgt = ((self.wl >= lo) & (self.wl <= hi)).astype(float)
        else:
            raise ValueError(f"unknown target '{self.target}'")

        self.colors = [mt.get(m).color for m in self.palette]
        self.rates = np.array([mt.get(m).deposition_rate for m in self.palette])

    # -- physics ------------------------------------------------------------
    def spectra(self, mat_idx, thick, count=True):
        """R(lambda, theta) for a batch of designs. Shape (B, W, A)."""
        mat_idx = np.atleast_2d(np.asarray(mat_idx, int))
        thick = np.atleast_2d(np.asarray(thick, float))
        nl = self.n_pal[mat_idx]                      # (B, N, W)
        R, _ = rt(nl, thick, self.n_inc, self.n_sub, self.wl,
                  self.angles, self.pol, chunk=self.chunk)
        if count:
            self.counter.add(mat_idx.shape[0])
        return R

    def merit_from_R(self, R):
        """Merit from an (B, W, A) reflectance cube."""
        err = np.abs(R - self.R_tgt[None, :, None])
        wgt = self.w_spec[None, :, None] * self.w_ang[None, None, :]
        if np.isinf(self.p_norm):
            return err.max(axis=(1, 2))
        s = np.sum(wgt * err ** self.p_norm, axis=(1, 2))
        return s ** (1.0 / self.p_norm)

    def merit(self, mat_idx, thick, count=True):
        """Merit of a batch of designs. Lower is better."""
        return self.merit_from_R(self.spectra(mat_idx, thick, count=count))

    # -- robust variant (CS5) ----------------------------------------------
    def cvar_merit(self, mat_idx, thick, sigma=2.0, n_mc=32, alpha=0.9, rng=None):
        """CVaR_alpha of the merit under Gaussian thickness errors (nm).

        Links this work to the earlier flow-matching + CVaR paper.
        """
        rng = np.random.default_rng(rng)
        mat_idx = np.atleast_2d(np.asarray(mat_idx, int))
        thick = np.atleast_2d(np.asarray(thick, float))
        B, N = thick.shape
        pert = thick[:, None, :] + rng.normal(0.0, sigma, size=(B, n_mc, N))
        pert = np.clip(pert, 0.0, None)
        m = self.merit(np.repeat(mat_idx, n_mc, axis=0),
                       pert.reshape(B * n_mc, N)).reshape(B, n_mc)
        m.sort(axis=1)
        k = max(1, int(np.ceil((1.0 - alpha) * n_mc)))
        return m[:, -k:].mean(axis=1)

    # -- reporting metrics --------------------------------------------------
    def report(self, mat_idx, thick):
        R = self.spectra(np.atleast_2d(mat_idx), np.atleast_2d(thick), count=False)
        thick = np.atleast_1d(thick)
        eff = int(np.sum(np.asarray(thick) > self.d_min + 1e-9))
        Rm = R[0].mean(axis=1)
        return {
            "merit": float(self.merit_from_R(R)[0]),
            "R_mean_%": float(100.0 * np.sum(self.w_spec * Rm)),
            "R_max_%": float(100.0 * Rm.max()),
            "R_min_%": float(100.0 * Rm.min()),
            "total_thickness_nm": float(np.sum(thick)),
            "effective_layers": eff,
        }


# --- case studies from section 6.1 -------------------------------------------

def make_problem(code, n_layers=None, **kw):
    code = code.upper()
    spec = CASE_STUDIES[code].copy()
    spec.update(kw)
    if n_layers is not None:
        spec["n_layers"] = n_layers
    return CoatingProblem(name=code, **spec)


CASE_STUDIES = {
    # ---- anti-reflection family (paper 1) ----
    "CS1": dict(
        palette=["SiO2", "TiO2", "MgF2", "Ta2O5"],
        n_layers=8,
        wl=np.linspace(400.0, 800.0, 41),
        angles=np.array([0.0]),
        target="AR", substrate="BK7",
        d_min=10.0, d_max=250.0,
    ),
    "CS2": dict(
        palette=["SiO2", "TiO2", "MgF2", "Ta2O5", "Si3N4"],
        n_layers=10,
        wl=np.linspace(400.0, 1100.0, 57),
        angles=np.deg2rad([0.0, 15.0, 30.0, 45.0, 60.0]),
        target="AR", substrate="Si", weights="solar",
        d_min=10.0, d_max=250.0,
    ),
    "CS5": dict(
        palette=["SiO2", "TiO2", "MgF2", "Ta2O5"],
        n_layers=10,
        wl=np.linspace(400.0, 800.0, 41),
        angles=np.array([0.0]),
        target="AR", substrate="BK7",
        d_min=10.0, d_max=250.0,
    ),
    # ---- reflector family (paper 2) ----
    "CS3": dict(
        palette=["SiO2", "Ta2O5"],
        n_layers=20,
        wl=np.linspace(800.0, 1200.0, 41),
        angles=np.array([0.0]),
        target="mirror", substrate="BK7",
        d_min=20.0, d_max=350.0,
    ),
    "CS4": dict(
        palette=["SiO2", "TiO2", "MgF2", "Ta2O5", "Si3N4", "HfO2"],
        n_layers=24,
        wl=np.linspace(400.0, 900.0, 51),
        angles=np.array([0.0]),
        target="mirror", substrate="BK7",
        d_min=15.0, d_max=300.0,
    ),
    # ---- rank-comparison targets for the C3 study ----
    "NOTCH": dict(
        palette=["SiO2", "Ta2O5"],
        n_layers=12,
        wl=np.linspace(500.0, 750.0, 51),
        angles=np.array([0.0]),
        target="notch", notch_band=(610.0, 640.0), substrate="BK7",
        d_min=20.0, d_max=300.0,
    ),
}
