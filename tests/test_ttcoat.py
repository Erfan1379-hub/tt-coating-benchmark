"""Unit tests. Run with `python -m pytest tests -q` or `python tests/test_ttcoat.py`."""

import numpy as np
import pytest

from ttcoat import (FeasibilityMPS, QTTEncoder, make_problem, run_tt)
from ttcoat import materials as mt
from ttcoat.entanglement import cut_spectra, effective_ranks, tt_svd_ranks
from ttcoat.maxvol import maxvol
from ttcoat.tmm import qwot, rt

WL = np.array([450.0, 550.0, 650.0])


def test_bare_interface_matches_fresnel():
    n0, ns = mt.get("AIR")(WL), mt.get("BK7")(WL)
    R, T = rt(np.ones((1, 1, WL.size), complex), np.zeros((1, 1)), n0, ns, WL)
    ana = np.abs((n0 - ns) / (n0 + ns)) ** 2
    assert np.allclose(R[0, :, 0], ana, atol=1e-12)
    assert np.allclose(R[0, :, 0] + T[0, :, 0], 1.0, atol=1e-12)


def test_quarter_wave_matches_closed_form():
    n0, ns = mt.get("AIR")(WL), mt.get("BK7")(WL)
    n1 = mt.get("MgF2")(WL)
    d = qwot(n1, 550.0)[1]
    R, _ = rt(n1.reshape(1, 1, -1), np.full((1, 1), d), n0, ns, WL)
    ana = np.abs((n0[1] * ns[1] - n1[1] ** 2) / (n0[1] * ns[1] + n1[1] ** 2)) ** 2
    assert abs(R[0, 1, 0] - ana) < 1e-12


@pytest.mark.parametrize("pol", ["s", "p"])
def test_oblique_matches_fresnel(pol):
    n0, ns = mt.get("AIR")(WL), mt.get("BK7")(WL)
    th = np.array([np.deg2rad(45.0)])
    R, _ = rt(np.ones((1, 1, WL.size), complex), np.zeros((1, 1)), n0, ns, WL,
              th, pol)
    c0 = np.cos(th)
    ct = np.sqrt(1 - (n0[:, None] * np.sin(th) / ns[:, None]) ** 2)
    r = ((n0[:, None] * c0 - ns[:, None] * ct) / (n0[:, None] * c0 + ns[:, None] * ct)
         if pol == "s" else
         (ns[:, None] * c0 - n0[:, None] * ct) / (ns[:, None] * c0 + n0[:, None] * ct))
    assert np.allclose(R[0, :, 0], np.abs(r[:, 0]) ** 2, atol=1e-12)


def test_zero_thickness_layers_are_transparent():
    n0, ns = mt.get("AIR")(WL), mt.get("BK7")(WL)
    nl = mt.material_stack(["TiO2", "SiO2", "Ta2O5"], WL)[None]
    R0, _ = rt(nl, np.zeros((1, 3)), n0, ns, WL)
    Rb, _ = rt(np.ones((1, 1, WL.size), complex), np.zeros((1, 1)), n0, ns, WL)
    assert np.allclose(R0, Rb, atol=1e-12)


def test_batched_equals_looped():
    p = make_problem("CS1", n_layers=5)
    rng = np.random.default_rng(0)
    M = rng.integers(0, p.K, (7, 5))
    T = rng.uniform(p.d_min, p.d_max, (7, 5))
    batch = p.merit(M, T)
    one = np.array([p.merit(M[i:i + 1], T[i:i + 1])[0] for i in range(7)])
    assert np.allclose(batch, one)


def test_encoder_roundtrip():
    enc = QTTEncoder(6, 4, bits=8, d_min=10.0, d_max=250.0)
    rng = np.random.default_rng(1)
    M = rng.integers(0, 4, (32, 6))
    T = rng.uniform(10.0, 250.0, (32, 6))
    M2, T2 = enc.decode(enc.encode(M, T))
    assert np.array_equal(M, M2)
    assert np.max(np.abs(T - T2)) <= enc.resolution_nm / 2 + 1e-9


def test_encoder_orders_have_same_design_space():
    a = QTTEncoder(4, 3, 5, 10.0, 200.0, order="layer")
    b = QTTEncoder(4, 3, 5, 10.0, 200.0, order="scale")
    assert a.D == b.D
    assert sorted(a.mode_sizes) == sorted(b.mode_sizes)
    M = np.array([[0, 1, 2, 0]])
    T = np.array([[50.0, 60.0, 70.0, 80.0]])
    for enc in (a, b):
        M2, T2 = enc.decode(enc.encode(M, T))
        assert np.array_equal(M, M2)


def test_maxvol_finds_a_full_rank_submatrix():
    rng = np.random.default_rng(3)
    A = rng.normal(size=(40, 5))
    I = maxvol(A)
    assert len(np.unique(I)) == 5
    assert abs(np.linalg.det(A[I])) > 1e-8


def test_feasibility_sampler_never_violates():
    enc = QTTEncoder(8, 4, 6, 10.0, 250.0)
    cons = FeasibilityMPS(enc, no_repeat=True, max_total_nm=450.0,
                          rates=np.ones(4))
    idx = cons.sample(300, rng=0)
    m, d = enc.decode(idx)
    assert np.all(m[:, 1:] != m[:, :-1])
    assert d.sum(axis=1).max() <= 450.0 + 1e-6
    assert cons.feasible(idx).all()


def test_feasibility_rejects_a_known_violation():
    enc = QTTEncoder(4, 3, 4, 10.0, 200.0)
    cons = FeasibilityMPS(enc, no_repeat=True)
    bad = enc.encode(np.array([[1, 1, 2, 0]]), np.full((1, 4), 50.0))
    good = enc.encode(np.array([[1, 0, 2, 0]]), np.full((1, 4), 50.0))
    assert not cons.feasible(bad)[0]
    assert cons.feasible(good)[0]


def test_repair_makes_indices_feasible():
    enc = QTTEncoder(6, 4, 5, 10.0, 250.0)
    cons = FeasibilityMPS(enc, no_repeat=True, max_total_nm=400.0,
                          rates=np.ones(4))
    rng = np.random.default_rng(5)
    idx = enc.random(50, rng)
    assert cons.feasible(cons.repair(idx, rng)).all()


def test_tt_svd_ranks_recover_a_rank_one_tensor():
    a, b, c = np.arange(1, 5.0), np.arange(1, 4.0), np.arange(1, 3.0)
    Y = a[:, None, None] * b[None, :, None] * c[None, None, :]
    assert list(tt_svd_ranks(Y, eps=1e-8)) == [1, 1, 1, 1]


def test_effective_rank_is_monotone_in_eps():
    rng = np.random.default_rng(7)
    Y = rng.normal(size=(4, 4, 4))
    loose = effective_ranks(cut_spectra(Y), eps=1e-1)
    tight = effective_ranks(cut_spectra(Y), eps=1e-6)
    assert np.all(loose <= tight)


def test_counter_matches_number_of_designs():
    p = make_problem("CS1", n_layers=4)
    p.counter.reset()
    p.merit(np.zeros((11, 4), int), np.full((11, 4), 100.0))
    assert p.counter.calls == 11


def test_run_tt_improves_on_a_random_design():
    p = make_problem("CS1", n_layers=6)
    rng = np.random.default_rng(0)
    base = np.median(p.merit(rng.integers(0, p.K, (500, 6)),
                             rng.uniform(p.d_min, p.d_max, (500, 6))))
    r = run_tt(p, bits=5, rank=4, sweeps=6, budget=4000, seed=0)
    assert r["merit"] < 0.25 * base
    assert p.counter.calls <= 4000 + 4000  # budget plus the refinement tail


def test_fixed_materials_keeps_the_sequence():
    p = make_problem("CS3", n_layers=8)
    seq = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    r = run_tt(p, bits=5, rank=3, sweeps=4, budget=2500, seed=0,
               fixed_materials=seq)
    assert np.array_equal(r["mat"], seq)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q"]))
