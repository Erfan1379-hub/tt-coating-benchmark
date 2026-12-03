"""Execute every code cell of a notebook with tiny budgets.

Not a substitute for running the real thing, but it catches the errors that
matter: a typo in a keyword, a figure function called with the wrong shape, a
cell that depends on a name defined in a cell that was deleted.

    python tools/smoke_notebooks.py notebooks/Paper1_AR_TTCoating.ipynb
"""

import json
import sys
import time
import traceback

import matplotlib
matplotlib.use("Agg")

OVERRIDE = """
QUICK = True
SEEDS = (0,)
BUDGET = 2000
try:
    Ns = [6, 8]
except NameError:
    pass
"""


def run(path):
    nb = json.load(open(path))
    ns = {"__name__": "__main__"}
    ok = True
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        t0 = time.time()
        try:
            exec(compile(src, f"cell{i}", "exec"), ns)
            if "BUDGET" in src and "SEEDS" in src:
                exec(OVERRIDE, ns)
            if "Ns = " in src:
                exec("Ns = [6, 8]", ns)
            print(f"  cell {i:3d}  ok   {time.time() - t0:6.1f}s")
        except Exception:
            ok = False
            print(f"  cell {i:3d}  FAIL {time.time() - t0:6.1f}s")
            traceback.print_exc()
            break
    return ok


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p)
        if not run(p):
            sys.exit(1)
    print("smoke test passed")
