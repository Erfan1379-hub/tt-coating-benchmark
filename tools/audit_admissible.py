"""Audit every stored design against the admissibility rules (i)-(v).
Usage: python tools/audit_admissible.py  -> results/rev2/audit.json"""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import revision_runs as rr
from ttcoat import films

TOL = 1e-6
def check(seq, thick, cap):
    v = []
    N = len(seq)
    if not 4 <= N <= 8: v.append("N")
    if any(d < 10 - TOL or d > 250 + TOL for d in thick): v.append("thickness_bounds")
    if any(a == b for a, b in zip(seq, seq[1:])): v.append("adjacent_repeat")
    if cap is not None and cap in seq[1:]: v.append("cap_not_outermost")
    if len({s for s in seq if s != cap}) > 2: v.append("more_than_2_noncap")
    return v

out = {}
for pal in ("EB", "MS"):
    cap = films.PALETTES[pal]["cap"]
    R = rr.OUT
    src = {}
    ref = json.load(open(f"{R}/ref_{pal}.json"))
    src["enumeration_best+top10"] = [ref["best"]] + ref["top10"]
    rp = json.load(open(f"{R}/refplus_{pal}.json"))
    src["enumeration_64start"] = [rp["best"]] + rp["rows"]
    nd = json.load(open(f"{R}/needle_{pal}.json"))
    src["needle_per_pair"] = nd["per_pair"]
    tt = json.load(open(f"{R}/tt_{pal}.json"))
    src["tt_cross_nominal"] = tt["runs"]
    cv = []
    for f in sorted(glob.glob(f"{R}/cvar_{pal}/seed*.json")):
        d = json.load(open(f)); seq = d["sequence"]
        cv.append(dict(materials=seq, thick=d["nominal"]["thick"], _tag="nominal"))
        for k, v in d["methods"].items():
            cv.append(dict(materials=seq, thick=v["thick"], _tag=k))
    src["cvar_designs"] = cv
    res = {}
    for name, items in src.items():
        bad, n = [], 0
        for it in items:
            seq = it.get("materials") or it.get("seq")
            if seq is None: continue
            n += 1
            v = check(seq, it["thick"], cap)
            if v: bad.append(dict(tag=it.get("_tag", it.get("pair")), violations=v, seq=seq,
                                  thick=[round(x, 3) for x in it["thick"]]))
        res[name] = dict(n_checked=n, n_violating=len(bad), details=bad[:10])
    out[pal] = res
    print(pal, {k: (v["n_checked"], v["n_violating"]) for k, v in res.items()})
json.dump(out, open(f"{rr.OUT}/rev2/audit.json", "w"), indent=1)
