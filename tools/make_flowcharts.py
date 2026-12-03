"""Fig. 7: flowcharts of (a) the TT-cross optimizer and (b) the tolerance-aware study protocol."""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
P = os.path.join(os.path.dirname(__file__), "..", "paper"); os.makedirs(P, exist_ok=True)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 6.6,
                     "pdf.fonttype": 42})
MM = 1 / 25.4
fig, axs = plt.subplots(1, 2, figsize=(180 * MM, 118 * MM), gridspec_kw=dict(wspace=0.06))

def box(ax, x, y, w, h, text, fc="#eef3fa", dia=False):
    if dia:
        ax.add_patch(plt.Polygon([[x - w / 2, y], [x, y + h / 2], [x + w / 2, y], [x, y - h / 2]], fc="#fdf3e1", ec="k", lw=0.6))
    else:
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.005,rounding_size=0.012", fc=fc, ec="k", lw=0.6))
    ax.text(x, y, text, ha="center", va="center", fontsize=6.2, linespacing=1.15)

def arrow(ax, p, q, txt=None, off=(0.02, 0.0), ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.6, color="k", ls=ls, shrinkA=0, shrinkB=0))
    if txt: ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], txt, fontsize=5.8, ha="left", va="center")

a = axs[0]; a.set_xlim(0, 1); a.set_ylim(0, 1); a.axis("off")
a.text(0.0, 0.985, "a", fontsize=9, fontweight="bold", va="top")
a.text(0.5, 0.985, "TT-cross optimizer (per run)", ha="center", va="top", fontsize=7.2, fontweight="bold")
ys = [0.90, 0.78, 0.65, 0.52, 0.39, 0.25, 0.11]
box(a, 0.5, ys[0], 0.82, 0.085, "Encode design as binary/quantised tensor: per layer one\nmaterial mode (nominal study only) + 7 thickness bits")
box(a, 0.5, ys[1], 0.82, 0.085, "Automaton: only prefixes with a feasible\ncompletion are proposed (rules iii–v)")
box(a, 0.5, ys[2], 0.82, 0.085, "Init: random index sets I<s, I>s (r = 4);\ntemperature τ = 1.5")
box(a, 0.5, ys[3], 0.82, 0.095, "Sweep over cores s: evaluate fibre (TMM batch),\napply Φ(y), QR, maxvol → new index sets;\ncache every design; τ ← τ·γ  (1.5 → 0.1)")
box(a, 0.5, ys[4], 0.56, 0.105, "sets changed,\nbudget left?", dia=True)
box(a, 0.5, ys[5], 0.82, 0.085, "Return best cached design (restart with new seed if\nsets froze before the budget was spent)")
box(a, 0.5, ys[6], 0.82, 0.085, "L-BFGS-B polish (nominal study only); its evaluations\ncount against the 4×10⁴-TMM budget")
for i in range(3): arrow(a, (0.5, ys[i] - 0.043), (0.5, ys[i + 1] + 0.043))
arrow(a, (0.5, ys[3] - 0.048), (0.5, ys[4] + 0.053))
arrow(a, (0.5, ys[4] - 0.053), (0.5, ys[5] + 0.043), "no", off=(0.02, 0))
a.add_patch(FancyArrowPatch((0.78, ys[4]), (0.96, ys[4]), arrowstyle="-", lw=0.6, color="k"))
a.add_patch(FancyArrowPatch((0.96, ys[4]), (0.96, ys[3]), arrowstyle="-", lw=0.6, color="k"))
a.add_patch(FancyArrowPatch((0.96, ys[3]), (0.91, ys[3]), arrowstyle="-|>", mutation_scale=7, lw=0.6, color="k"))
a.text(0.80, ys[4] + 0.025, "yes", fontsize=5.8)
arrow(a, (0.5, ys[5] - 0.043), (0.5, ys[6] + 0.043))

b = axs[1]; b.set_xlim(0, 1); b.set_ylim(0, 1); b.axis("off")
b.text(0.0, 0.985, "b", fontsize=9, fontweight="bold", va="top")
b.text(0.5, 0.985, "Tolerance-aware study protocol", ha="center", va="top", fontsize=7.2, fontweight="bold")
box(b, 0.5, 0.90, 0.9, 0.085, "Enumerate admissible sequences (200 EB / 60 MS),\n16-start L-BFGS-B each → best 8-layer sequence")
box(b, 0.5, 0.77, 0.9, 0.085, "Nominal design for that sequence: 64-start L-BFGS-B\n(≈ 5×10⁴ TMM) — start cost counted")
b.add_patch(FancyBboxPatch((0.03, 0.30), 0.94, 0.38, boxstyle="round,pad=0.005,rounding_size=0.012", fc="white", ec="#555", lw=0.6, ls="--"))
b.text(0.5, 0.655, "Equal cap: 3.2×10⁵ TMM per run (1 design = 32 TMM)", ha="center", fontsize=6.2, style="italic")
for x, t in ((0.16, "Nelder–Mead\n(from nominal)"), (0.39, "Dual\nannealing"), (0.62, "CMA-ES\n(IPOP)"), (0.85, "TT-cross\n(7 bits/layer)")):
    box(b, x, 0.555, 0.20, 0.11, t)
b.text(0.5, 0.40, "Warm-start arms: CMA-ES (σ₀ = 5 nm) and DA from the nominal design.\nStart-cost arms: NM from random / 1 / 16 / 64-start designs.", ha="center", fontsize=5.9, linespacing=1.3)
box(b, 0.5, 0.21, 0.9, 0.085, "Search objective: CVaR₀.₉ of F over 32 common\nGaussian thickness draws (σ = 2 nm)")
box(b, 0.5, 0.07, 0.9, 0.095, "Re-score each returned design on 2000 independent draws;\nbias and SD of the 32-draw estimate vs 20000 draws")
arrow(b, (0.5, 0.90 - 0.043), (0.5, 0.77 + 0.043)); arrow(b, (0.5, 0.77 - 0.043), (0.5, 0.68))
arrow(b, (0.5, 0.30), (0.5, 0.21 + 0.043)); arrow(b, (0.5, 0.21 - 0.043), (0.5, 0.07 + 0.048))
for e in ("pdf", "png"): fig.savefig(os.path.join(P, f"Fig7.{e}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(P, "Fig7.tiff"), dpi=600, bbox_inches="tight", pad_inches=0.02, pil_kwargs={"compression": "tiff_lzw"})
