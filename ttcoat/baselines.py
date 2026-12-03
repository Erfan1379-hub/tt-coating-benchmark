"""Baselines, all run at an equal TMM-call budget (section 6.3).

Every routine has the same signature and returns the same record, so the
comparison table and the convergence figure are built from one loop. Designs
are mixed: an integer material vector and a real thickness vector.

The implementations are deliberately self-contained (numpy + scipy only) so a
Colab runtime needs no extra installs. `cma_es` uses the `cma` package when it
is available and falls back to a plain (mu, lambda) evolution strategy
otherwise.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import dual_annealing, minimize

__all__ = ["random_search", "genetic", "pso", "cma_es", "annealing",
           "multistart_lbfgs", "default_sequence", "BASELINES", "run_baseline"]


class _Tracker:
    """Best-so-far curve against the number of evaluated designs."""

    def __init__(self, problem, cons_check=None):
        self.p = problem
        self.cons = cons_check
        self.calls = 0
        self.best = np.inf
        self.best_design = None
        self.hc, self.hm = [], []

    def evaluate(self, M, T):
        M = np.atleast_2d(M).astype(int)
        T = np.atleast_2d(T).astype(float)
        v = self.p.merit(M, T)
        if self.cons is not None:
            v = v + self.cons(M, T)
        self.calls += M.shape[0]
        i = int(np.argmin(v))
        if v[i] < self.best:
            self.best = float(v[i])
            self.best_design = (M[i].copy(), T[i].copy())
        self.hc.append(self.calls)
        self.hm.append(self.best)
        return v

    def result(self, name):
        return dict(name=name, merit=self.best, design=self.best_design,
                    calls=self.calls,
                    history=(np.array(self.hc), np.array(self.hm)))


def default_sequence(p, n=None):
    """Alternating low/high index sequence: the standard hand-made starting
    stack, and a much fairer frozen-material baseline than cycling the whole
    palette."""
    n = n or p.n_layers
    nr = np.array([np.real(p.n_pal[k]).mean() for k in range(p.K)])
    lo, hi = int(np.argmin(nr)), int(np.argmax(nr))
    # layer 0 is the outermost layer: low index on top for AR, high for a mirror
    first, second = (lo, hi) if p.target == "AR" else (hi, lo)
    seq = np.empty(n, dtype=int)
    seq[0::2] = first
    seq[1::2] = second
    return seq


def _sample(p, n, rng):
    M = rng.integers(0, p.K, size=(n, p.n_layers))
    T = rng.uniform(p.d_min, p.d_max, size=(n, p.n_layers))
    return M, T


def random_search(p, budget, rng=None, batch=256, **kw):
    rng = np.random.default_rng(rng)
    tr = _Tracker(p, kw.get("cons_check"))
    while tr.calls < budget:
        n = min(batch, budget - tr.calls)
        tr.evaluate(*_sample(p, n, rng))
    return tr.result("Random")


def genetic(p, budget, rng=None, pop=64, p_mut=0.15, elite=0.15, **kw):
    rng = np.random.default_rng(rng)
    tr = _Tracker(p, kw.get("cons_check"))
    M, T = _sample(p, pop, rng)
    f = tr.evaluate(M, T)
    n_el = max(2, int(elite * pop))
    while tr.calls < budget:
        order = np.argsort(f)
        Me, Te = M[order[:n_el]], T[order[:n_el]]
        # tournament selection
        a = rng.integers(0, pop, (pop, 2))
        win = np.where(f[a[:, 0]] < f[a[:, 1]], a[:, 0], a[:, 1])
        Mc, Tc = M[win].copy(), T[win].copy()
        # uniform crossover
        part = rng.permutation(pop)
        mask = rng.random((pop, p.n_layers)) < 0.5
        Mc = np.where(mask, Mc, Mc[part])
        Tc = np.where(mask, Tc, Tc[part])
        # mutation
        mm = rng.random((pop, p.n_layers)) < p_mut
        Mc = np.where(mm, rng.integers(0, p.K, (pop, p.n_layers)), Mc)
        tm = rng.random((pop, p.n_layers)) < p_mut
        Tc = np.where(tm, Tc + rng.normal(0, 0.12 * (p.d_max - p.d_min),
                                          (pop, p.n_layers)), Tc)
        Tc = np.clip(Tc, p.d_min, p.d_max)
        Mc[:n_el], Tc[:n_el] = Me, Te
        n = min(pop, budget - tr.calls)
        if n <= 0:
            break
        M, T = Mc[:n], Tc[:n]
        f = tr.evaluate(M, T)
        pop = n
    return tr.result("GA")


def pso(p, budget, rng=None, swarm=48, w=0.72, c1=1.5, c2=1.5, **kw):
    """PSO on a relaxed space; the material coordinate is rounded on read."""
    rng = np.random.default_rng(rng)
    tr = _Tracker(p, kw.get("cons_check"))
    N = p.n_layers
    X = np.concatenate([rng.uniform(0, p.K - 1e-6, (swarm, N)),
                        rng.uniform(p.d_min, p.d_max, (swarm, N))], axis=1)
    V = rng.normal(0, 0.05, X.shape) * np.concatenate(
        [np.full(N, p.K), np.full(N, p.d_max - p.d_min)])

    def unpack(Z):
        return Z[:, :N].astype(int), np.clip(Z[:, N:], p.d_min, p.d_max)

    f = tr.evaluate(*unpack(X))
    P, fp = X.copy(), f.copy()
    g = X[np.argmin(f)].copy()
    while tr.calls < budget:
        r1, r2 = rng.random(X.shape), rng.random(X.shape)
        V = w * V + c1 * r1 * (P - X) + c2 * r2 * (g[None] - X)
        X = X + V
        X[:, :N] = np.clip(X[:, :N], 0, p.K - 1e-6)
        X[:, N:] = np.clip(X[:, N:], p.d_min, p.d_max)
        n = min(swarm, budget - tr.calls)
        if n <= 0:
            break
        f = tr.evaluate(*unpack(X[:n]))
        imp = f < fp[:n]
        P[:n][imp], fp[:n][imp] = X[:n][imp], f[imp]
        g = P[np.argmin(fp)].copy()
    return tr.result("PSO")


def cma_es(p, budget, rng=None, mat_idx=None, sigma0=0.15, **kw):
    """CMA-ES on thicknesses with the material sequence frozen."""
    rng = np.random.default_rng(rng)
    tr = _Tracker(p, kw.get("cons_check"))
    N = p.n_layers
    if mat_idx is None:
        mat_idx = default_sequence(p, N)
    M1 = np.repeat(np.asarray(mat_idx, int)[None], 1, axis=0)
    span = p.d_max - p.d_min

    try:
        import cma  # noqa
        es = cma.CMAEvolutionStrategy(
            list(rng.uniform(0.2, 0.8, N)), sigma0,
            {"bounds": [0, 1], "verbose": -9, "seed": int(rng.integers(1e6))})
        while tr.calls < budget and not es.stop():
            X = np.array(es.ask())
            T = p.d_min + span * np.clip(X, 0, 1)
            f = tr.evaluate(np.repeat(M1, len(X), axis=0), T)
            es.tell(list(X), list(f))
        return tr.result("CMA-ES")
    except Exception:
        pass

    # separable CMA-ES fallback (diagonal covariance), no external package
    lam = 4 + int(3 * np.log(N))
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1.0 / np.sum(w ** 2)
    cs = (mueff + 2) / (N + mueff + 5)
    ds = 1 + 2 * max(0, np.sqrt((mueff - 1) / (N + 1)) - 1) + cs
    cc = (4 + mueff / N) / (N + 4 + 2 * mueff / N)
    c1 = 2.0 / ((N + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((N + 2) ** 2 + mueff))
    chiN = np.sqrt(N) * (1 - 1 / (4 * N) + 1 / (21 * N ** 2))

    m = rng.uniform(0.2, 0.8, N)
    sig = sigma0
    C = np.ones(N)
    ps = np.zeros(N)
    pc = np.zeros(N)
    gen = 0
    while tr.calls < budget:
        gen += 1
        Z = rng.normal(size=(lam, N))
        X = m + sig * Z * np.sqrt(C)
        Xc = np.clip(X, 0, 1)
        n = min(lam, budget - tr.calls)
        if n <= 0:
            break
        T = p.d_min + span * Xc[:n]
        f = tr.evaluate(np.repeat(M1, n, axis=0), T)
        order = np.argsort(f)[:min(mu, n)]
        ww = w[: len(order)] / w[: len(order)].sum()
        zmean = (ww[:, None] * Z[order]).sum(axis=0)
        m = np.clip(m + sig * zmean * np.sqrt(C), 0, 1)

        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * zmean
        hsig = (np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * gen)) / chiN
                < 1.4 + 2 / (N + 1))
        pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * zmean * np.sqrt(C)
        C = ((1 - c1 - cmu) * C
             + c1 * (pc ** 2 / np.maximum(C, 1e-12))
             + cmu * (ww[:, None] * Z[order] ** 2).sum(axis=0))
        C = np.clip(C, 1e-8, 1e8)
        sig = float(np.clip(sig * np.exp((cs / ds) * (np.linalg.norm(ps) / chiN - 1)),
                            1e-4, 0.6))
    return tr.result("ES")


def annealing(p, budget, rng=None, mat_idx=None, **kw):
    """scipy dual annealing on thicknesses, materials frozen."""
    rng = np.random.default_rng(rng)
    tr = _Tracker(p, kw.get("cons_check"))
    N = p.n_layers
    if mat_idx is None:
        mat_idx = default_sequence(p, N)
    M1 = np.asarray(mat_idx, int)[None]

    def f(x):
        if tr.calls >= budget:
            return tr.best
        return float(tr.evaluate(M1, x[None])[0])

    dual_annealing(f, bounds=[(p.d_min, p.d_max)] * N,
                   maxfun=budget, seed=int(rng.integers(1e6)),
                   no_local_search=False)
    return tr.result("Dual annealing")


def multistart_lbfgs(p, budget, rng=None, n_start=None, eps=0.05, **kw):
    """The strongest gradient baseline: many random starts, L-BFGS-B each."""
    rng = np.random.default_rng(rng)
    tr = _Tracker(p, kw.get("cons_check"))
    N = p.n_layers
    starts = 0
    while tr.calls < budget and (n_start is None or starts < n_start):
        starts += 1
        M1 = rng.integers(0, p.K, (1, N))
        x0 = rng.uniform(p.d_min, p.d_max, N)

        def fun(x):
            v = float(tr.evaluate(M1, x[None])[0])
            E = np.eye(N) * eps
            pert = np.clip(np.concatenate([x[None] + E, x[None] - E]),
                           p.d_min, p.d_max)
            g_vals = tr.evaluate(np.repeat(M1, 2 * N, axis=0), pert)
            return v, (g_vals[:N] - g_vals[N:]) / (2 * eps)

        minimize(fun, x0, jac=True, method="L-BFGS-B",
                 bounds=[(p.d_min, p.d_max)] * N,
                 options=dict(maxiter=60, ftol=1e-12))
    return tr.result("Multistart L-BFGS")


BASELINES = {
    "Random": random_search,
    "GA": genetic,
    "PSO": pso,
    "CMA-ES": cma_es,
    "Dual annealing": annealing,
    "Multistart L-BFGS": multistart_lbfgs,
}


def run_baseline(name, problem, budget, seed=0, **kw):
    problem.counter.reset()
    return BASELINES[name](problem, budget, rng=seed, **kw)
