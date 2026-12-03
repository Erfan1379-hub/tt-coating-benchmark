"""Measured optical constants of deposited thin films.

The dispersion models in `materials.py` are bulk Sellmeier fits (SiO2, MgF2,
Al2O3) and hand-set Cauchy fits (TiO2, Ta2O5, Si3N4, HfO2). A deposited film
differs from the bulk material, and its constants depend on the process. This
module therefore loads tabulated (n, k) of *films*, each measured on a named
process, from the refractiveindex.info database (CC0; files vendored unchanged
in `ttcoat/data/`).

Two process-consistent palettes are defined:

* ``EB``  electron-beam evaporation (with or without ion assistance):
  SiO2 (IAD, Gao 2013), Al2O3 / HfO2 / TiO2 (e-beam, Franta 2015),
  Ta2O5 (IAD, Gao 2012), MgF2 (e-beam, Franta 2017).
* ``MS``  magnetron sputtering:
  SiO2 and Nb2O5 (Lemarchand 2013, same laboratory and method),
  Ta2O5 (RF magnetron, Cheikh 2025), HfO2 (reactive magnetron, Bright 2012).

No MgF2 in the sputtering palette: fluorides are not deposited by oxide
magnetron processes. In the evaporation palette MgF2 is admitted only as the
outermost layer (see `constraints_matset.MaterialSetMPS`).
"""

from __future__ import annotations

import os

import numpy as np

from .materials import LIBRARY, Tabulated

__all__ = ["FILM_SOURCES", "load_film", "register_films", "PALETTES"]

_DATA = os.path.join(os.path.dirname(__file__), "data")

# name -> (file, process, short reference)
FILM_SOURCES = {
    "SiO2-IAD":  ("SiO2_Gao2013_IAD.yml",   "IAD e-beam",
                  "Gao, Lemarchand, Lequime, J. Eur. Opt. Soc. Rapid Publ. 8, 13010 (2013)"),
    "Ta2O5-IAD": ("Ta2O5_Gao2012_IAD.yml",  "IAD e-beam",
                  "Gao, Lemarchand, Lequime, Opt. Express 20, 15734 (2012)"),
    "Al2O3-EB":  ("Al2O3_Franta2015_EB.yml", "e-beam",
                  "Franta, Necas, Ohlidal, Giglia, Proc. SPIE 9628, 96281U (2015)"),
    "HfO2-EB":   ("HfO2_Franta2015_EB.yml",  "e-beam",
                  "Franta, Necas, Ohlidal, Appl. Opt. 54, 9108 (2015)"),
    "TiO2-EB":   ("TiO2_Franta2015_EB.yml",  "e-beam",
                  "Franta, Necas, Ohlidal, Giglia, Proc. SPIE 9628, 96281U (2015)"),
    "MgF2-EB":   ("MgF2_Franta2017_EB.yml",  "e-beam",
                  "Franta et al., Appl. Surf. Sci. 421, 424 (2017)"),
    "SiO2-MS":   ("SiO2_Lemarchand_MS.yml",  "magnetron",
                  "Lemarchand (2013), method of Gao et al., Opt. Express 20, 15734 (2012)"),
    "Nb2O5-MS":  ("Nb2O5_Lemarchand_MS.yml", "magnetron",
                  "Lemarchand (2013), method of Gao et al., Opt. Express 20, 15734 (2012)"),
    "Ta2O5-MS":  ("Ta2O5_Cheikh2025_MS.yml", "RF magnetron",
                  "Cheikh et al., J. Alloys Compd. 1040, 183273 (2025)"),
    "HfO2-MS":   ("HfO2_Bright2012_MS.yml",  "reactive magnetron",
                  "Bright et al., Thin Solid Films 520, 6793 (2012)"),
}

_COLORS = {"SiO2": "#7fa8d4", "Ta2O5": "#d46a6a", "Al2O3": "#c8b8e0",
           "HfO2": "#8fbf8f", "TiO2": "#e08a5c", "MgF2": "#a8d8c0",
           "Nb2O5": "#c9a227"}

PALETTES = {
    # order: low index first; the cap material (if any) last
    "EB": dict(palette=["SiO2-IAD", "Al2O3-EB", "HfO2-EB", "Ta2O5-IAD",
                        "TiO2-EB", "MgF2-EB"], cap="MgF2-EB"),
    "MS": dict(palette=["SiO2-MS", "HfO2-MS", "Ta2O5-MS", "Nb2O5-MS"],
               cap=None),
}


def _read_tabulated(path):
    """Minimal reader for a refractiveindex.info 'tabulated nk' YAML file."""
    rows, on = [], False
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("data: |"):
                on = True
                continue
            if on:
                parts = s.split()
                try:
                    vals = [float(v) for v in parts]
                except ValueError:
                    if rows:
                        break
                    continue
                if len(vals) >= 2:
                    rows.append(vals[:3] if len(vals) >= 3 else vals + [0.0])
                elif rows:
                    break
    a = np.array(rows, float)
    order = np.argsort(a[:, 0])
    return a[order, 0], a[order, 1], a[order, 2]


def load_film(name):
    fname, _, _ = FILM_SOURCES[name]
    wl, n, k = _read_tabulated(os.path.join(_DATA, fname))
    base = name.split("-")[0]
    return Tabulated(name, wl, n, k, color=_COLORS.get(base, "#888888"))


def register_films():
    """Add every film to `materials.LIBRARY` (idempotent)."""
    for name in FILM_SOURCES:
        if name not in LIBRARY:
            LIBRARY[name] = load_film(name)
    return LIBRARY


register_films()
