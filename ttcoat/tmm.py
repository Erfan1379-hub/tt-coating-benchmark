"""Batched transfer-matrix method (Macleod convention, N = n - i k).

The whole point of this module is that one call evaluates *many designs at
once*. TT-cross asks for a fibre of hundreds or thousands of designs per step;
looping over them in Python is the difference between ten seconds and ten
minutes (section 7.4 of the research plan).

Shapes used throughout
----------------------
    nl   (B, N, W)  complex index of each layer of each design
    d    (B, N)     physical thickness in nm
    n0   (W,)       incident medium
    nsub (W,)       substrate
    th   (A,)       incidence angles in radians (in the incident medium)

`reflectance` returns (B, W, A).
"""

from __future__ import annotations

import numpy as np

__all__ = ["reflectance", "rt", "TMMCounter", "qwot"]


def _cos_theta(n, kx):
    """cos(theta) inside a medium of index `n` for transverse wavevector `kx`.

    Branch chosen so that Re(cos) >= 0, i.e. the forward-propagating root.
    """
    val = 1.0 - (kx / n) ** 2
    c = np.sqrt(val.astype(complex))
    return np.where(c.real < 0, -c, c)


def rt(nl, d, n0, nsub, wl, th=0.0, pol="avg", chunk=None):
    """Reflectance and transmittance of a batch of stacks.

    Parameters
    ----------
    nl : (B, N, W) complex
    d : (B, N) float, nanometres
    n0, nsub : (W,) complex
    wl : (W,) float, nanometres
    th : scalar or (A,) float, radians
    pol : 's', 'p' or 'avg'
    chunk : optional batch size for memory-bounded evaluation

    Returns
    -------
    R, T : (B, W, A) float
    """
    nl = np.asarray(nl, dtype=complex)
    d = np.asarray(d, dtype=float)
    if nl.ndim == 2:  # single design
        nl = nl[None]
        d = d[None]
    B = nl.shape[0]

    if chunk is not None and B > chunk:
        Rs, Ts = [], []
        for s in range(0, B, chunk):
            r, t = rt(nl[s:s + chunk], d[s:s + chunk], n0, nsub, wl, th, pol)
            Rs.append(r)
            Ts.append(t)
        return np.concatenate(Rs, 0), np.concatenate(Ts, 0)

    wl = np.atleast_1d(np.asarray(wl, float))
    th = np.atleast_1d(np.asarray(th, float))
    n0 = np.atleast_1d(np.asarray(n0, complex))
    nsub = np.atleast_1d(np.asarray(nsub, complex))

    # transverse wavevector, conserved through the stack -> (W, A)
    kx = n0[:, None] * np.sin(th)[None, :]

    c0 = _cos_theta(n0[:, None], kx)          # (W, A)
    csub = _cos_theta(nsub[:, None], kx)      # (W, A)

    pols = ("s", "p") if pol == "avg" else (pol,)
    R_acc, T_acc = 0.0, 0.0

    for p in pols:
        eta0 = n0[:, None] * c0 if p == "s" else n0[:, None] / c0
        etas = nsub[:, None] * csub if p == "s" else nsub[:, None] / csub

        # characteristic matrix, accumulated over layers
        m11 = np.ones((B, wl.size, th.size), dtype=complex)
        m12 = np.zeros_like(m11)
        m21 = np.zeros_like(m11)
        m22 = np.ones_like(m11)

        for i in range(nl.shape[1]):
            ni = nl[:, i, :, None]                       # (B, W, 1)
            ci = _cos_theta(ni, kx[None])                # (B, W, A)
            eta = ni * ci if p == "s" else ni / ci
            delta = 2.0 * np.pi * ni * ci * d[:, i, None, None] / wl[None, :, None]

            cd, sd = np.cos(delta), np.sin(delta)
            a11, a12 = cd, 1j * sd / eta
            a21, a22 = 1j * eta * sd, cd

            m11, m12, m21, m22 = (
                m11 * a11 + m12 * a21,
                m11 * a12 + m12 * a22,
                m21 * a11 + m22 * a21,
                m21 * a12 + m22 * a22,
            )

        Bv = m11 + m12 * etas[None]
        Cv = m21 + m22 * etas[None]

        denom = eta0[None] * Bv + Cv
        r = (eta0[None] * Bv - Cv) / denom
        R_acc = R_acc + np.abs(r) ** 2
        T_acc = T_acc + 4.0 * eta0[None].real * etas[None].real / np.abs(denom) ** 2

    n_p = len(pols)
    return (R_acc / n_p).real, (T_acc / n_p).real


def reflectance(nl, d, n0, nsub, wl, th=0.0, pol="avg", chunk=None):
    return rt(nl, d, n0, nsub, wl, th, pol, chunk)[0]


def qwot(n_layer, wl0):
    """Quarter-wave optical thickness in nm at the reference wavelength."""
    return wl0 / (4.0 * np.real(n_layer))


class TMMCounter:
    """Counts evaluated designs, not Python calls.

    Every comparison in the paper is made at equal TMM budget (section 6.3,
    'golden rule'), so the budget has to be measured in designs.
    """

    def __init__(self):
        self.calls = 0
        self.batches = 0

    def add(self, n):
        self.calls += int(n)
        self.batches += 1

    def reset(self):
        self.calls = 0
        self.batches = 0
