"""Dispersive optical constants n(lambda) - i k(lambda).

Every material is a callable object: `mat(wl_nm) -> complex ndarray`.
Sellmeier / Cauchy coefficients are taken from the standard references cited
in each docstring so that the values can be checked against
refractiveindex.info.

Sign convention: n_complex = n - 1j*k  (matches exp(+i*delta) in tmm.py).
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "Material",
    "Sellmeier",
    "Cauchy",
    "Tabulated",
    "LIBRARY",
    "get",
    "material_stack",
    "VOID",
]


class Material:
    """Base class. Subclasses implement `_n(wl_um)` returning complex n."""

    name = "material"
    color = "#888888"
    deposition_rate = 1.0  # nm/s, used by the deposition-time constraint

    def __call__(self, wl_nm):
        wl_um = np.atleast_1d(np.asarray(wl_nm, dtype=float)) * 1e-3
        return np.asarray(self._n(wl_um), dtype=complex)

    def _n(self, wl_um):  # pragma: no cover - abstract
        raise NotImplementedError

    def __repr__(self):
        return f"<{self.name}>"


class Sellmeier(Material):
    """n^2 - 1 = sum_i B_i l^2 / (l^2 - C_i), l in micrometres.

    `k_tail` adds a weak Urbach-like absorption tail
    k(l) = k0 * exp(-(l - l0)/w) for l > 0, which matters for TiO2 and Ta2O5
    in the blue (section 7.3 of the research plan).
    """

    def __init__(self, name, B, C, color="#888888", rate=1.0, k_tail=None):
        self.name = name
        self.B = np.asarray(B, float)
        self.C = np.asarray(C, float)
        self.color = color
        self.deposition_rate = rate
        self.k_tail = k_tail

    def _n(self, wl_um):
        l2 = wl_um[..., None] ** 2
        n2 = 1.0 + np.sum(self.B * l2 / (l2 - self.C), axis=-1)
        n = np.sqrt(np.maximum(n2, 1e-6))
        k = np.zeros_like(n)
        if self.k_tail is not None:
            k0, l0, w = self.k_tail
            k = k0 * np.exp(-(wl_um - l0) / w)
            k = np.clip(k, 0.0, 1.0)
        return n - 1j * k


class Cauchy(Material):
    """n = A + B/l^2 + C/l^4 with an optional exponential k tail."""

    def __init__(self, name, A, B=0.0, C=0.0, color="#888888", rate=1.0, k_tail=None):
        self.name = name
        self.A, self.B, self.C = A, B, C
        self.color = color
        self.deposition_rate = rate
        self.k_tail = k_tail

    def _n(self, wl_um):
        n = self.A + self.B / wl_um**2 + self.C / wl_um**4
        k = np.zeros_like(n)
        if self.k_tail is not None:
            k0, l0, w = self.k_tail
            k = np.clip(k0 * np.exp(-(wl_um - l0) / w), 0.0, 1.0)
        return n - 1j * k


class Tabulated(Material):
    """Linear interpolation of a measured (lambda, n, k) table."""

    def __init__(self, name, wl_um, n, k=None, color="#888888", rate=1.0):
        self.name = name
        self.wl = np.asarray(wl_um, float)
        self.n_tab = np.asarray(n, float)
        self.k_tab = np.zeros_like(self.n_tab) if k is None else np.asarray(k, float)
        self.color = color
        self.deposition_rate = rate

    def _n(self, wl_um):
        n = np.interp(wl_um, self.wl, self.n_tab)
        k = np.interp(wl_um, self.wl, self.k_tab)
        return n - 1j * k


class Constant(Material):
    def __init__(self, name, n, k=0.0, color="#888888", rate=1.0):
        self.name = name
        self.n0, self.k0 = n, k
        self.color = color
        self.deposition_rate = rate

    def _n(self, wl_um):
        return np.full(wl_um.shape, self.n0 - 1j * self.k0, dtype=complex)


class Void(Material):
    """A 'zero layer': index-matched to its surroundings.

    Used as an extra material choice so the optimiser can switch a layer off
    and therefore search over a variable number of effective layers
    (risk row 6 of the research plan).
    """

    name = "void"
    color = "#e8e8e8"
    deposition_rate = 1e9  # deposits instantly -> no time budget cost

    def _n(self, wl_um):
        return np.ones(wl_um.shape, dtype=complex)


VOID = Void()

# --- library -----------------------------------------------------------------
# SiO2:  Malitson, J. Opt. Soc. Am. 55, 1205 (1965)
# MgF2:  Dodge, Appl. Opt. 23, 1980 (1984), ordinary ray
# Al2O3: Malitson, J. Opt. Soc. Am. 52, 1377 (1962), ordinary ray
# BK7:   SCHOTT catalogue
# TiO2 / Ta2O5 / Si3N4: Cauchy fits of sputtered thin-film data
# Si:    Green, Sol. Energy Mater. Sol. Cells 92, 1305 (2008), coarse grid

LIBRARY = {
    "SiO2": Sellmeier(
        "SiO2",
        B=[0.6961663, 0.4079426, 0.8974794],
        C=[0.0684043**2, 0.1162414**2, 9.896161**2],
        color="#7fa8d4", rate=0.35,
    ),
    "MgF2": Sellmeier(
        "MgF2",
        B=[0.48755108, 0.39875031, 2.3120353],
        C=[0.04338408**2, 0.09461442**2, 23.793604**2],
        color="#a8d8c0", rate=0.40,
    ),
    "Al2O3": Sellmeier(
        "Al2O3",
        B=[1.4313493, 0.65054713, 5.3414021],
        C=[0.0726631**2, 0.1193242**2, 18.028251**2],
        color="#c8b8e0", rate=0.25,
    ),
    "TiO2": Cauchy(
        "TiO2", A=2.2882, B=0.03018, C=0.0021,
        color="#e08a5c", rate=0.15, k_tail=(3.0e-3, 0.40, 0.055),
    ),
    "Ta2O5": Cauchy(
        "Ta2O5", A=2.0800, B=0.02454, C=0.0012,
        color="#d46a6a", rate=0.20, k_tail=(1.2e-3, 0.40, 0.050),
    ),
    "Si3N4": Cauchy(
        "Si3N4", A=1.9200, B=0.01340, C=0.0006,
        color="#b0a06a", rate=0.22, k_tail=(4.0e-4, 0.40, 0.045),
    ),
    "HfO2": Cauchy(
        "HfO2", A=1.9000, B=0.01500, C=0.0004,
        color="#8fbf8f", rate=0.18, k_tail=(3.0e-4, 0.40, 0.045),
    ),
    "AIR": Constant("AIR", 1.0, color="#ffffff"),
    "BK7": Sellmeier(
        "BK7",
        B=[1.03961212, 0.231792344, 1.01046945],
        C=[0.00600069867, 0.0200179144, 103.560653],
        color="#d9d9d9",
    ),
    "Si": Tabulated(
        "Si",
        wl_um=[0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75,
               0.80, 0.90, 1.00, 1.10, 1.20, 1.40, 1.60],
        n=[5.000, 5.483, 5.570, 4.676, 4.293, 4.084, 3.947, 3.851, 3.782,
           3.729, 3.688, 3.628, 3.577, 3.545, 3.523, 3.497, 3.482],
        k=[4.150, 2.987, 0.387, 0.161, 0.075, 0.043, 0.026, 0.017, 0.012,
           0.008, 0.006, 0.003, 1.0e-4, 1.0e-5, 0.0, 0.0, 0.0],
        color="#4a4a4a",
    ),
    "VOID": VOID,
}


def get(name):
    """Look up a material by name (case sensitive, as in LIBRARY)."""
    if isinstance(name, Material):
        return name
    return LIBRARY[name]


def material_stack(names, wl_nm):
    """Pre-evaluate a list of materials on a wavelength grid.

    Returns an array of shape (len(names), len(wl_nm)) of complex indices.
    Pre-evaluating once and indexing later is what keeps the TMM inner loop
    free of Python-level dispersion calls.
    """
    wl = np.atleast_1d(np.asarray(wl_nm, float))
    return np.stack([get(m)(wl) for m in names], axis=0)
