"""Rank / entanglement of the merit tensor with measured film data (path C check).
4 layers, 3 bits, full tensor. Control: the same entries randomly permuted."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, revision_runs as rr
from ttcoat.experiments import rank_study
from ttcoat.entanglement import cut_spectra, entropy_profile, effective_ranks
out = {}
for pal in ("EB", "MS"):
    p = rr.problem(pal); p.wl = np.linspace(400, 800, 21); p.__init__(name=pal, palette=p.palette, n_layers=4, wl=p.wl, d_min=10, d_max=250, substrate="BK7")
    r = rank_study(p, bits=2, n_layers=4, eps=1e-2)
    # control: permute entries of the transformed tensor
    from ttcoat.entanglement import full_merit_tensor
    from ttcoat.encoding import QTTEncoder
    enc = QTTEncoder(4, p.K, 2, 10, 250, order="layer")
    Y = full_merit_tensor(p, enc, transform="exp", tau=1.0)
    Yp = np.random.default_rng(0).permutation(Y.ravel()).reshape(Y.shape)
    sp = cut_spectra(Yp)
    out[pal] = dict(shape=list(r["tensor_shape"]), eff_rank=[int(x) for x in r["eff_rank"]],
                    entropy=[float(x) for x in r["entropy"]],
                    control_eff_rank=[int(x) for x in effective_ranks(sp, 1e-2)],
                    control_entropy=[float(x) for x in entropy_profile(sp)],
                    max_bond=[int(min(np.prod(Y.shape[:i+1]), np.prod(Y.shape[i+1:]))) for i in range(Y.ndim-1)])
    print(pal, "rank", out[pal]["eff_rank"], "\n   control", out[pal]["control_eff_rank"], "\n   max", out[pal]["max_bond"], flush=True)
rr.dump("rank_real", out)
