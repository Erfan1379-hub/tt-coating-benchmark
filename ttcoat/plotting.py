"""Publication figures.

One place for the visual identity of both papers, so every figure in the two
manuscripts shares fonts, colours and spacing. Each function returns the
matplotlib figure; `save` writes a PDF (for the manuscript) and a PNG (for
slides and for the notebook) side by side.
"""

from __future__ import annotations

import os
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

__all__ = ["use_style", "save", "PALETTE", "METHOD_STYLE", "CMAP",
           "fig_spectrum", "fig_convergence", "fig_stack", "fig_index_profile",
           "fig_entanglement", "fig_heatmap", "fig_angle_map",
           "fig_robustness", "fig_rank_vs_hardness", "fig_summary_bars",
           "fig_constraint_compare", "fig_ablation_lines", "fig_pareto"]


PALETTE = {
    "tt": "#1b3b6f",
    "tt_light": "#4a7fc1",
    "ga": "#c05746",
    "pso": "#d9a441",
    "cma": "#3f7d5a",
    "anneal": "#7d5ba6",
    "lbfgs": "#5a5a5a",
    "random": "#9aa5b1",
    "target": "#111111",
    "accent": "#c05746",
    "grid": "#d8dde3",
}

METHOD_STYLE = {
    "TT-cross": dict(color=PALETTE["tt"], lw=2.4, zorder=5),
    "TT-cross + L-BFGS": dict(color=PALETTE["tt"], lw=2.4, zorder=6),
    "TT (ours)": dict(color=PALETTE["tt"], lw=2.4, zorder=6),
    "GA": dict(color=PALETTE["ga"], lw=1.7, ls="--"),
    "PSO": dict(color=PALETTE["pso"], lw=1.7, ls="-."),
    "CMA-ES": dict(color=PALETTE["cma"], lw=1.7, ls=":"),
    "ES": dict(color=PALETTE["cma"], lw=1.7, ls=":"),
    "Dual annealing": dict(color=PALETTE["anneal"], lw=1.7, ls="--"),
    "Multistart L-BFGS": dict(color=PALETTE["lbfgs"], lw=1.7, ls="-."),
    "Random": dict(color=PALETTE["random"], lw=1.5, ls=":"),
}

CMAP = LinearSegmentedColormap.from_list(
    "ttcoat", ["#0d1f3c", "#1b3b6f", "#4a7fc1", "#9ec5e8", "#f2e8d5",
               "#e8b04b", "#c05746", "#6d1f18"])

CMAP_SEQ = LinearSegmentedColormap.from_list(
    "ttcoat_seq", ["#f7f9fc", "#c3d5ea", "#6d9dcd", "#2f5e9e", "#12294d"])


def use_style(fontsize=10.5, serif=True):
    """Apply the shared style. Call once at the top of a notebook."""
    fam = ["DejaVu Serif", "Times New Roman", "Nimbus Roman"] if serif else \
        ["DejaVu Sans", "Helvetica", "Arial"]
    mpl.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "font.family": "serif" if serif else "sans-serif",
        "font.serif" if serif else "font.sans-serif": fam,
        "font.size": fontsize,
        "axes.titlesize": fontsize + 1.0,
        "axes.labelsize": fontsize,
        "axes.linewidth": 0.9,
        "axes.edgecolor": "#3a3a3a",
        "axes.facecolor": "white",
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.7,
        "grid.alpha": 0.9,
        "legend.frameon": False,
        "legend.fontsize": fontsize - 1.2,
        "legend.handlelength": 2.2,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.labelsize": fontsize - 1.0,
        "ytick.labelsize": fontsize - 1.0,
        "lines.antialiased": True,
        "mathtext.fontset": "dejavuserif" if serif else "dejavusans",
        "figure.constrained_layout.use": True,
    })


def save(fig, path, formats=("pdf", "png")):
    """Write the figure next to the manuscript. Returns the written paths."""
    base, ext = os.path.splitext(path)
    if ext:
        formats = (ext.lstrip("."),)
    os.makedirs(os.path.dirname(base) or ".", exist_ok=True)
    out = []
    for f in formats:
        p = f"{base}.{f}"
        fig.savefig(p)
        out.append(p)
    return out


def _panel_label(ax, text, dx=-0.15, dy=1.02):
    ax.text(dx, dy, text, transform=ax.transAxes, fontweight="bold",
            fontsize=mpl.rcParams["font.size"] + 1, va="top", ha="left")


# --- 1. spectral performance --------------------------------------------------

def fig_spectrum(problem, designs, labels=None, logy=None, band=None,
                 title=None, show_target=True, inset=None, figsize=(6.6, 4.0)):
    """R(lambda) for one or more designs against the target.

    `designs` is a list of (mat_idx, thickness) tuples.
    """
    labels = labels or [f"design {i+1}" for i in range(len(designs))]
    if logy is None:
        logy = problem.target == "AR"

    fig, ax = plt.subplots(figsize=figsize)
    wl = problem.wl

    if band is not None:
        ax.axvspan(band[0], band[1], color=PALETTE["tt_light"], alpha=0.10, lw=0)

    # a zero target is invisible on a log axis, so only draw it when it helps
    if show_target and not (logy and problem.R_tgt.max() <= 0):
        ax.plot(wl, 100 * problem.R_tgt, color=PALETTE["target"], lw=1.1,
                ls=(0, (4, 3)), alpha=0.8, label="target", zorder=2)

    for (m, d), lab in zip(designs, labels):
        R = problem.spectra(np.atleast_2d(m), np.atleast_2d(d), count=False)[0]
        Rm = R.mean(axis=1)
        st = METHOD_STYLE.get(lab, dict(lw=1.8))
        ax.plot(wl, 100 * Rm, label=lab, **st)
        if R.shape[1] > 1:
            ax.fill_between(wl, 100 * R.min(axis=1), 100 * R.max(axis=1),
                            color=st.get("color", "grey"), alpha=0.13, lw=0)

    ax.set_xlabel(r"wavelength $\lambda$ (nm)")
    ax.set_ylabel("reflectance $R$ (%)")
    ax.set_xlim(wl.min(), wl.max())
    if logy:
        ax.set_yscale("log")
        ax.set_ylabel("reflectance $R$ (%, log scale)")
    else:
        ax.set_ylim(0, 105)
    if title:
        ax.set_title(title, loc="left", pad=8)
    ax.legend(loc="best", ncols=1)

    if inset is not None:
        axi = ax.inset_axes(inset.get("rect", [0.55, 0.55, 0.42, 0.40]))
        axi.set_facecolor("white")
        axi.patch.set_alpha(1.0)
        axi.set_zorder(20)  # keep the main curves from bleeding through
        for sp in ("top", "right"):
            axi.spines[sp].set_visible(True)
        lo, hi = inset["xlim"]
        for (m, d), lab in zip(designs, labels):
            R = problem.spectra(np.atleast_2d(m), np.atleast_2d(d),
                                count=False)[0].mean(axis=1)
            st = METHOD_STYLE.get(lab, dict(lw=1.5))
            axi.plot(wl, 100 * R, **{**st, "lw": 1.4})
        axi.set_xlim(lo, hi)
        if inset.get("ylim"):
            axi.set_ylim(*inset["ylim"])
        if inset.get("logy", logy):
            axi.set_yscale("log")
        axi.grid(alpha=0.5)
        axi.tick_params(labelsize=7)
        ax.indicate_inset_zoom(axi, edgecolor="#8a8a8a", alpha=0.55, lw=0.8)
    return fig


# --- 2. convergence -----------------------------------------------------------

def _stair(x, y, grid):
    """Best-so-far value of a run on a common call grid."""
    x = np.asarray(x, float)
    y = np.minimum.accumulate(np.asarray(y, float))
    out = np.interp(grid, x, y, left=np.nan, right=y[-1])
    return out


def fig_convergence(runs, budget=None, title=None, xlog=True, ylog=True,
                    figsize=(6.6, 4.2), annotate_speedup=None):
    """Median merit with an IQR band against the number of TMM calls.

    `runs` maps a method name to a list of (calls, merit) curves, one per seed.
    """
    fig, ax = plt.subplots(figsize=figsize)
    all_max = max(np.max(c) for v in runs.values() for c, _ in v)
    budget = budget or all_max
    grid = np.unique(np.round(np.logspace(1, np.log10(budget), 220)).astype(int))

    finals = {}
    for name, curves in runs.items():
        Y = np.vstack([_stair(c, m, grid) for c, m in curves])
        # a run contributes nothing to the grid points before its first
        # evaluation; those columns are all-NaN on purpose
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(Y, axis=0)
            q1 = np.nanpercentile(Y, 25, axis=0)
            q3 = np.nanpercentile(Y, 75, axis=0)
        st = METHOD_STYLE.get(name, dict(lw=1.7))
        ax.plot(grid, med, label=name, **st)
        ax.fill_between(grid, q1, q3, color=st.get("color", "grey"),
                        alpha=0.15, lw=0)
        finals[name] = med

    if annotate_speedup and annotate_speedup[0] in finals:
        a, b = annotate_speedup
        target = np.nanmin(finals[a]) * 1.05
        ia = np.flatnonzero(finals[a] <= target)
        ib = np.flatnonzero(finals[b] <= target)
        if ia.size and ib.size:
            xa, xb = grid[ia[0]], grid[ib[0]]
            ax.annotate("", xy=(xa, target), xytext=(xb, target),
                        arrowprops=dict(arrowstyle="<->", color="#444444", lw=1.1))
            ax.text(np.sqrt(xa * xb), target * 1.12,
                    rf"$\times${xb / xa:.0f} fewer calls", ha="center",
                    fontsize=mpl.rcParams["font.size"] - 1.5, color="#333333")

    if xlog:
        ax.set_xscale("log")
    if ylog:
        ax.set_yscale("log")
    ax.set_xlabel("number of TMM evaluations")
    ax.set_ylabel("best merit so far")
    if title:
        ax.set_title(title, loc="left", pad=8)
    ax.legend(loc="upper right", ncols=2)
    return fig


# --- 3. stack diagram ---------------------------------------------------------

def fig_stack(problem, mat_idx, thick, title=None, figsize=(4.2, 5.4),
              annotate_min_nm=12.0, compare=None):
    """Layer stack drawn to scale, substrate at the bottom."""
    mat_idx = np.asarray(mat_idx, int).ravel()
    thick = np.asarray(thick, float).ravel()
    stacks = [(mat_idx, thick)]
    names = [title or "design"]
    if compare is not None:
        stacks.append((np.asarray(compare[0], int).ravel(),
                       np.asarray(compare[1], float).ravel()))
        names.append(compare[2] if len(compare) > 2 else "reference")

    fig, axes = plt.subplots(1, len(stacks), figsize=figsize, sharey=True,
                             squeeze=False)
    tot_max = max(t.sum() for _, t in stacks)

    for ax, (m, t), nm in zip(axes[0], stacks, names):
        y = 0.0
        for i in range(len(t))[::-1]:  # bottom layer drawn first
            c = problem.colors[m[i]]
            ax.add_patch(Rectangle((0, y), 1, t[i], facecolor=c,
                                   edgecolor="white", lw=0.8))
            if t[i] >= annotate_min_nm:
                ax.text(0.5, y + t[i] / 2,
                        f"{problem.palette[m[i]]}  {t[i]:.0f}",
                        ha="center", va="center",
                        fontsize=mpl.rcParams["font.size"] - 2.5,
                        color="#111111" if _light(c) else "white")
            y += t[i]
        ax.add_patch(Rectangle((0, -0.10 * tot_max), 1, 0.10 * tot_max,
                               facecolor="#c9ccd1", edgecolor="white"))
        ax.text(0.5, -0.05 * tot_max, problem.substrate, ha="center",
                va="center", fontsize=mpl.rcParams["font.size"] - 2)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.12 * tot_max, 1.06 * tot_max)
        ax.set_xticks([])
        ax.grid(False)
        ax.set_title(f"{nm}\n{t.sum():.0f} nm total",
                     fontsize=mpl.rcParams["font.size"] - 0.5, pad=6)
    axes[0][0].set_ylabel("distance from substrate (nm)")
    return fig


def _light(hexcolor):
    h = hexcolor.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return 0.299 * r + 0.587 * g + 0.114 * b > 150


def fig_index_profile(problem, mat_idx, thick, wl0=None, figsize=(6.4, 3.0),
                      title=None):
    """Refractive-index profile n(z) as a staircase."""
    wl0 = wl0 or float(np.median(problem.wl))
    m = np.asarray(mat_idx, int).ravel()
    t = np.asarray(thick, float).ravel()
    n_at = np.array([np.interp(wl0, problem.wl, problem.n_pal[k].real)
                     for k in range(problem.K)])

    z = np.concatenate([[0.0], np.cumsum(t)])
    fig, ax = plt.subplots(figsize=figsize)
    n_sub = float(np.interp(wl0, problem.wl, problem.n_sub.real))
    ax.step(np.concatenate([[-40, 0], z[1:], [z[-1] + 40]]),
            np.concatenate([[n_sub, n_sub], n_at[m], [1.0, 1.0]])[:len(z) + 2],
            where="post", color=PALETTE["tt"], lw=1.9)
    for i in range(len(t)):
        ax.axvspan(z[i], z[i + 1], color=problem.colors[m[i]], alpha=0.35, lw=0)
    ax.axvspan(-40, 0, color="#c9ccd1", alpha=0.6, lw=0)
    ax.set_xlabel("depth $z$ from substrate (nm)")
    ax.set_ylabel(rf"$n(\lambda_0={wl0:.0f}\,$nm$)$")
    ax.set_xlim(-40, z[-1] + 40)
    if title:
        ax.set_title(title, loc="left", pad=6)
    return fig


# --- 4. rank and entanglement -------------------------------------------------

def fig_entanglement(spectra, entropies, cut_labels=None, eps=1e-2,
                     title=None, figsize=(7.6, 3.4), highlight=None):
    """Left: normalised singular values per cut. Right: entropy profile."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    n = len(spectra)
    cols = CMAP_SEQ(np.linspace(0.15, 0.95, n))

    for sv, c in zip(spectra, cols):
        s = sv / sv[0]
        ax1.semilogy(np.arange(1, len(s) + 1), np.maximum(s, 1e-18),
                     color=c, lw=1.3, alpha=0.95)
    ax1.axhline(eps, color=PALETTE["accent"], lw=1.0, ls="--")
    ax1.text(0.98, eps * 1.4, rf"$\varepsilon={eps:g}$", color=PALETTE["accent"],
             ha="right", transform=ax1.get_yaxis_transform(),
             fontsize=mpl.rcParams["font.size"] - 1.5)
    ax1.set_xlabel("singular-value index $k$")
    ax1.set_ylabel(r"$\sigma_k/\sigma_1$")
    ax1.set_xlim(1, max(24, min(64, max(len(s) for s in spectra))))
    ax1.set_ylim(1e-12, 2)
    _panel_label(ax1, "(a)")

    x = np.arange(1, len(entropies) + 1)
    ax2.plot(x, entropies, color=PALETTE["tt"], lw=1.9, marker="o", ms=4,
             mfc="white", mec=PALETTE["tt"])
    ax2.fill_between(x, 0, entropies, color=PALETTE["tt_light"], alpha=0.18, lw=0)
    if highlight is not None:
        ax2.axvspan(highlight[0], highlight[1], color=PALETTE["accent"],
                    alpha=0.12, lw=0)
    ax2.set_xlabel(cut_labels or "tensor bond index $s$")
    ax2.set_ylabel(r"entanglement entropy $S_i$ (nats)")
    ax2.set_xlim(1, len(entropies))
    _panel_label(ax2, "(b)")
    if title:
        fig.suptitle(title, x=0.02, ha="left", fontweight="bold")
    return fig


def fig_rank_vs_hardness(ranks, calls, labels=None, figsize=(5.2, 4.0),
                         title=None):
    """Effective TT rank against the effort a metaheuristic needs."""
    ranks = np.asarray(ranks, float)
    calls = np.asarray(calls, float)
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(ranks, calls, s=70, c=PALETTE["tt"], zorder=4,
               edgecolor="white", lw=1.2)
    if ranks.size >= 3:
        b = np.polyfit(np.log(ranks), np.log(calls), 1)
        xs = np.linspace(ranks.min() * 0.9, ranks.max() * 1.1, 50)
        ax.plot(xs, np.exp(np.polyval(b, np.log(xs))), color=PALETTE["accent"],
                lw=1.4, ls="--",
                label=rf"fit: calls $\propto r^{{{b[0]:.2f}}}$")
        r = np.corrcoef(np.log(ranks), np.log(calls))[0, 1]
        ax.text(0.03, 0.95, rf"Pearson $r={r:.2f}$ (log-log)",
                transform=ax.transAxes, va="top",
                fontsize=mpl.rcParams["font.size"] - 1.5)
        ax.legend(loc="lower right")
    if labels is not None:
        for x, y, l in zip(ranks, calls, labels):
            ax.annotate(l, (x, y), textcoords="offset points", xytext=(7, -3),
                        fontsize=mpl.rcParams["font.size"] - 2.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"effective TT rank at $1\%$ accuracy")
    ax.set_ylabel("GA calls to reach the same merit")
    if title:
        ax.set_title(title, loc="left", pad=8)
    return fig


# --- 5. maps, heatmaps, ablations --------------------------------------------

def fig_heatmap(Z, xticks, yticks, xlabel, ylabel, cbar_label,
                title=None, figsize=(5.4, 4.0), fmt="{:.3f}", cmap=None,
                lower_is_better=True):
    Z = np.asarray(Z, float)
    fig, ax = plt.subplots(figsize=figsize)
    cmap = cmap or (CMAP_SEQ.reversed() if lower_is_better else CMAP_SEQ)
    im = ax.imshow(Z, cmap=cmap, aspect="auto", origin="lower")
    ax.set_xticks(range(len(xticks)), [str(t) for t in xticks])
    ax.set_yticks(range(len(yticks)), [str(t) for t in yticks])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(False)
    vmid = np.nanmean(Z)
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            if np.isfinite(Z[i, j]):
                ax.text(j, i, fmt.format(Z[i, j]), ha="center", va="center",
                        fontsize=mpl.rcParams["font.size"] - 2.5,
                        color="white" if (Z[i, j] < vmid) == lower_is_better
                        else "#1a1a1a")
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label(cbar_label)
    cb.outline.set_visible(False)
    if title:
        ax.set_title(title, loc="left", pad=8)
    return fig


def fig_angle_map(problem, mat_idx, thick, n_theta=46, theta_max=70.0,
                  figsize=(6.2, 4.0), title=None, cmap=None):
    """R(lambda, theta) map for the final design."""
    th = np.deg2rad(np.linspace(0, theta_max, n_theta))
    saved = problem.angles, problem.w_ang
    problem.angles = th
    problem.w_ang = np.cos(th) / np.cos(th).sum()
    R = problem.spectra(np.atleast_2d(mat_idx), np.atleast_2d(thick),
                        count=False)[0]
    problem.angles, problem.w_ang = saved

    fig, ax = plt.subplots(figsize=figsize)
    mesh = ax.pcolormesh(problem.wl, np.rad2deg(th), 100 * R.T,
                         cmap=cmap or CMAP, shading="gouraud")
    cs = ax.contour(problem.wl, np.rad2deg(th), 100 * R.T,
                    levels=[0.5, 1, 2, 5, 20, 50, 90], colors="white",
                    linewidths=0.6, alpha=0.65)
    ax.clabel(cs, inline=True, fontsize=6.5, fmt="%g")
    ax.set_xlabel(r"wavelength $\lambda$ (nm)")
    ax.set_ylabel(r"angle of incidence $\theta$ (deg)")
    ax.grid(False)
    cb = fig.colorbar(mesh, ax=ax, pad=0.02)
    cb.set_label("reflectance $R$ (%)")
    cb.outline.set_visible(False)
    if title:
        ax.set_title(title, loc="left", pad=8)
    return fig


def fig_ablation_lines(x, curves, xlabel, ylabel, title=None,
                       figsize=(5.6, 3.8), xlog=False, ylog=True):
    fig, ax = plt.subplots(figsize=figsize)
    cols = CMAP_SEQ(np.linspace(0.25, 0.9, len(curves)))
    for (name, (med, lo, hi)), c in zip(curves.items(), cols):
        ax.plot(x, med, color=c, lw=1.9, marker="o", ms=4, mfc="white",
                label=name)
        ax.fill_between(x, lo, hi, color=c, alpha=0.16, lw=0)
    if xlog:
        ax.set_xscale("log")
    if ylog:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    if title:
        ax.set_title(title, loc="left", pad=8)
    return fig


# --- 6. statistics ------------------------------------------------------------

def fig_summary_bars(results, figsize=(6.2, 3.6), title=None, ylabel="final merit",
                     ylog=True):
    """Median final merit per method with an IQR error bar."""
    names = list(results)
    med = np.array([np.median(results[n]) for n in names])
    q1 = np.array([np.percentile(results[n], 25) for n in names])
    q3 = np.array([np.percentile(results[n], 75) for n in names])
    order = np.argsort(med)
    names = [names[i] for i in order]
    med, q1, q3 = med[order], q1[order], q3[order]

    fig, ax = plt.subplots(figsize=figsize)
    cols = [METHOD_STYLE.get(n, {}).get("color", PALETTE["random"]) for n in names]
    ax.bar(names, med, color=cols, width=0.62, edgecolor="white", lw=0.8)
    ax.errorbar(names, med, yerr=[med - q1, q3 - med], fmt="none",
                ecolor="#333333", elinewidth=1.0, capsize=3)
    for i, (n, v) in enumerate(zip(names, med)):
        ax.text(i, v, f"  {v:.3g}", rotation=90, ha="center", va="bottom",
                fontsize=mpl.rcParams["font.size"] - 2.5)
    if ylog:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=22)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    if title:
        ax.set_title(title, loc="left", pad=8)
    return fig


def fig_robustness(samples, labels=None, figsize=(5.6, 3.8), title=None,
                   ylabel="merit under thickness error"):
    """Monte-Carlo tolerance study as a violin plus median marker."""
    labels = labels or [f"design {i+1}" for i in range(len(samples))]
    fig, ax = plt.subplots(figsize=figsize)
    parts = ax.violinplot(samples, showextrema=False, widths=0.75)
    for i, b in enumerate(parts["bodies"]):
        c = METHOD_STYLE.get(labels[i], {}).get("color", PALETTE["tt"])
        b.set_facecolor(c)
        b.set_alpha(0.35)
        b.set_edgecolor(c)
        b.set_linewidth(1.0)
    for i, s in enumerate(samples, start=1):
        ax.plot([i], [np.median(s)], marker="o", ms=5, color="#1a1a1a", zorder=5)
        ax.plot([i, i], [np.percentile(s, 10), np.percentile(s, 90)],
                color="#1a1a1a", lw=1.1, zorder=4)
    ax.set_xticks(range(1, len(samples) + 1), labels)
    ax.tick_params(axis="x", rotation=15)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", pad=8)
    return fig


def fig_constraint_compare(records, figsize=(6.4, 3.8), title=None):
    """Feasible fraction and merit, tensor constraint versus soft penalty."""
    names = list(records)
    feas = np.array([records[n]["feasible_frac"] for n in names])
    merit = np.array([records[n]["merit"] for n in names])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    cols = [PALETTE["tt"] if "tensor" in n.lower() else PALETTE["ga"]
            for n in names]
    ax1.bar(names, 100 * feas, color=cols, width=0.6, edgecolor="white")
    ax1.set_ylabel("feasible designs (%)")
    ax1.set_ylim(0, 105)
    ax1.tick_params(axis="x", rotation=18)
    _panel_label(ax1, "(a)")
    ax2.bar(names, merit, color=cols, width=0.6, edgecolor="white")
    ax2.set_ylabel("merit of the returned design")
    ax2.set_yscale("log")
    ax2.tick_params(axis="x", rotation=18)
    _panel_label(ax2, "(b)")
    for ax in (ax1, ax2):
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right")
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    return fig


def fig_pareto(points, labels=None, xlabel="total thickness (nm)",
               ylabel="merit", figsize=(5.4, 4.0), title=None):
    """Scatter of designs with the Pareto front traced."""
    P = np.asarray(points, float)
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(P[:, 0], P[:, 1], s=26, color=PALETTE["random"], alpha=0.65,
               edgecolor="none", label="explored designs")
    order = np.argsort(P[:, 0])
    front, best = [], np.inf
    for i in order:
        if P[i, 1] < best:
            best = P[i, 1]
            front.append(i)
    F = P[front]
    ax.plot(F[:, 0], F[:, 1], color=PALETTE["tt"], lw=1.8, marker="o", ms=5,
            mfc="white", label="Pareto front")
    if labels is not None:
        for i in front:
            ax.annotate(labels[i], P[i], textcoords="offset points",
                        xytext=(6, 5),
                        fontsize=mpl.rcParams["font.size"] - 2.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_yscale("log")
    ax.legend()
    if title:
        ax.set_title(title, loc="left", pad=8)
    return fig


def legend_only(names, figsize=(6.0, 0.5)):
    """A standalone legend strip, useful for multi-panel manuscript figures."""
    fig, ax = plt.subplots(figsize=figsize)
    handles = [Line2D([], [], **METHOD_STYLE.get(n, dict(lw=1.7))) for n in names]
    ax.legend(handles, names, ncols=min(len(names), 4), loc="center")
    ax.axis("off")
    return fig
