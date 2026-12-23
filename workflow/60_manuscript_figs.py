#!/usr/bin/env python3
"""Remake Figures 2-6 of the manuscript (main.pdf) with the seed-43 model (seed 43, data/mleds centred slabs, split_v2).

  fig2  NMAE by category | readout-latent UMAP + 50 largest-error probes | top / cross-section views of that structure
  fig3  dipole error | planar dq(z) of the worst slab | Bader charge error | Bader basin boundary of the worst structure
  fig4  non-SCF energy | force | work function errors | V(z) - E_F, DFT density vs ML density (needs 24_run_wf_lvhar.sh)
  fig5  SCF iterations, ML start (+ GT PAW occupancies) vs cold start (superposition of atomic densities)
  fig6  error vs density descriptor (Spearman annotated)
fig5 and fig6 are names of this script only: fig5 is Figure 6 of the manuscript, and fig6 is Figure 5.

Categories, order, colours and display names are those of the manuscript.  Panels b/c of fig2 and d of fig3 are the
rendered PNGs of py-scripts/project_structure_umap.py / plot_config_grid_errors.py / 33_bader_boundary.py (vector
originals sit next to them), so the composite PDF carries those panels as images.
Writes figures/ms_fig{2..6}.{png,pdf,svg}.  Usage: python 60_manuscript_figs.py [2 3 4 5 6]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

REV = Path(__file__).resolve().parent
REPO = REV.parent
sys.path.insert(0, str(REPO / "py-scripts"))
import plot_style  # noqa: E402
from plot_style import savefig  # noqa: E402

plot_style.apply()
# mathtext in the body font (Liberation Sans = Arial metrics; Arial itself is not installed on this host), Computer Modern only for glyphs it lacks (integral sign)
plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
                     "mathtext.bf": "Liberation Sans:bold", "mathtext.sf": "Liberation Sans", "mathtext.fallback": "cm"})
FIG = REV / "figures"
EV = REV / "results/eval/s43"
UMAP = REPO / "evaluation_results/readout_s43/umap"

ORDER = ["CuO/Cu Bulk", "Cu Metal Surface", "CuxO Surface", "Cu Coverage", "Cu+Adsorbate", "Reaction"]  # top to bottom
COLORS = {"CuxO Surface": "#2ecc71", "CuO/Cu Bulk": "#f1c40f", "Cu Coverage": "#8c8c8c", "Reaction": "#9b59b6",
          "Cu+Adsorbate": "#e74c3c", "Cu Metal Surface": "#3498db"}
NAME = {"CuO/Cu Bulk": "CuO/Cu Bulk", "Cu Metal Surface": "Cu Metal Surface", "CuxO Surface": "CuxO Surface",
        "Cu Coverage": r"$n$-CO@Cu", "Cu+Adsorbate": r"C$_x$H$_y$O$_z$@Cu", "Reaction": r"H$_2$O + C$_x$H$_y$O$_z$@Cu"}
NAME_SHORT = {**NAME, "Cu Metal Surface": "Cu Metal\nSurface", "CuxO Surface": "CuxO\nSurface", "CuO/Cu Bulk": "CuO/Cu\nBulk",
              "Reaction": r"H$_2$O+C$_x$H$_y$O$_z$" "\n@Cu"}
# Font sizes follow ACS (JPCL) figure practice: Arial/Helvetica, 7-8 pt text at the size the figure is PLACED in the manuscript.
# Every script figure is drawn on a large canvas and scaled down by LaTeX, so each size below is given as the target size in the
# printed figure (pt) and divided by the figure's scale factor K = placed width / native width (set per figure, _K[0]).
ACS_PT = {"panel": 9, "label": 8, "tick": 7, "note": 7}       # panel letters (bold) | axis labels | tick + category labels | legends, in-plot text
K_PLACED = {"fig2": 0.441, "fig3": 0.414, "fig4": 0.451, "fig5": 0.443, "fig6": 0.55}   # placed width (0.95 / 0.95 / 0.95 / 0.75 / 0.88 of 6.5 in) / native width
_K = [1.0]


def sz(kind: str) -> float:
    return ACS_PT[kind] / _K[0]


def use_k(key: str) -> None:
    """Select the figure's scale factor and make the matplotlib defaults (anything not sized explicitly) follow the same tiers."""
    _K[0] = K_PLACED[key]
    plt.rcParams.update({"font.size": sz("tick"), "axes.labelsize": sz("label"), "axes.titlesize": sz("label"),
                         "xtick.labelsize": sz("tick"), "ytick.labelsize": sz("tick"), "legend.fontsize": sz("note")})




def panel(ax, letter, dx=-0.16, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=sz("panel"), fontweight="bold", va="bottom", ha="left")


def violins_h(ax, data: dict, cats, positions=None, width=0.8, hatch=None, alpha=0.65, darken=0.0):
    """Horizontal violins, categories listed top to bottom; median / min / max ticks as in the manuscript."""
    n = len(cats)
    pos = positions if positions is not None else [n - i for i in range(n)]
    ok = [(c, p) for c, p in zip(cats, pos) if len(data.get(c, [])) > 1]
    parts = ax.violinplot([data[c] for c, _ in ok], positions=[p for _, p in ok], vert=False, showmedians=True,
                          showextrema=True, widths=width)
    for body, (c, _) in zip(parts["bodies"], ok):
        fc = tuple((1 - darken) * v for v in matplotlib.colors.to_rgb(COLORS[c]))   # darken: fraction mixed towards black
        body.set_facecolor(fc); body.set_alpha(alpha); body.set_edgecolor("black"); body.set_linewidth(0.6)
        if hatch:
            body.set_hatch(hatch)
    for k in ("cmedians", "cmins", "cmaxes", "cbars"):
        parts[k].set_color("white" if (darken > 0 and k == "cmedians") else "black"); parts[k].set_linewidth(1.5 if k == "cmedians" else 1.0)
    return parts


def violins_v(ax, data: dict, cats, log=False, width=0.8):
    """Vertical violins (log10 of the data if log), categories left to right."""
    ok = [(i + 1, c) for i, c in enumerate(cats) if len(data.get(c, [])) > 1]
    vals = [np.log10(data[c]) if log else np.asarray(data[c]) for _, c in ok]
    parts = ax.violinplot(vals, positions=[i for i, _ in ok], vert=True, showmedians=True, showextrema=True, widths=width)
    for body, (_, c) in zip(parts["bodies"], ok):
        body.set_facecolor(COLORS[c]); body.set_alpha(0.65); body.set_edgecolor("black"); body.set_linewidth(0.6)
    for k in ("cmedians", "cmins", "cmaxes", "cbars"):
        parts[k].set_color("black"); parts[k].set_linewidth(1.5 if k == "cmedians" else 1.0)
    ax.set_xticks(range(1, len(cats) + 1))
    ax.set_xticklabels([NAME[c] for c in cats], rotation=35, ha="right", fontsize=sz("tick"))
    if log:
        lo, hi = ax.get_ylim()
        ticks = np.arange(np.ceil(lo), np.floor(hi) + 1)
        ax.set_yticks(ticks); ax.set_yticklabels([rf"$10^{{{int(t)}}}$" for t in ticks])
        ax.set_yticks([np.log10(m * 10.0 ** e) for e in np.arange(np.floor(lo), np.ceil(hi)) for m in range(2, 10)], minor=True)
        ax.tick_params(axis="y", which="minor", length=3)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.tick_params(axis="y", labelsize=sz("tick"))
    return parts


def by_cat(df, col):
    return {c: df.loc[df.category == c, col].dropna().to_numpy() for c in ORDER}


def load_all() -> pd.DataFrame:
    ev = pd.read_csv(EV / "per_structure.csv")
    ns = pd.read_csv(REV / "results/nscf/per_structure.csv").drop(columns=["category", "n_atoms"])
    de = pd.read_csv(REV / "results/descriptors/descriptors_per_structure.csv")[["name", "s_pred_all", "planar_abs_err"]]
    df = ev.merge(ns, on="name", how="left").merge(de, on="name", how="left")
    # work functions: LVHAR runs (24_run_wf_lvhar.sh), V_vac(planar LOCPOT) - E_F, replaces the old OUTCAR-based columns (28_aggregate_wf.py)
    wf = pd.read_csv(REV / "results/wf_s43/per_slab.csv")[["name", "wf_up_gt", "wf_lo_gt", "wf_up_ml", "wf_lo_ml"]]
    df = df.drop(columns=[c for c in wf.columns if c != "name" and c in df.columns]).merge(wf, on="name", how="left")
    df["abs_dmu"] = df.d_mu_z_D.abs()
    df["abs_dE"] = df.dE_per_atom_meV.abs()
    df["l1_err"] = df.nmae_norm_pct / 100 * df.N_GT            # integral |drho| dV in electrons
    for s in ("up", "lo"):
        df[f"wf_err_{s}"] = (df[f"wf_{s}_ml"] - df[f"wf_{s}_gt"]).abs() * 1000
    df["wf_err"] = df[["wf_err_up", "wf_err_lo"]].max(axis=1)
    return df


def _img(ax, path, crop=None, extent=None):
    im = mpimg.imread(path)
    if crop is not None:
        y0, y1, x0, x1 = crop
        im = im[y0:y1, x0:x1]
    ax.imshow(im, extent=extent, aspect="auto" if extent else "equal")
    if extent is None:
        ax.axis("off")


PANELS = FIG / "panels"


def save_panels(fig, groups, stem):
    """Write every panel of a composite figure as its own PNG/PDF/SVG in figures/panels/<stem>/: redraw with all other axes (and
    figure-level legends) hidden, cropped to the tight bounding box of the panel's axes (panel letter included)."""
    from matplotlib.transforms import Bbox
    out = PANELS / stem; out.mkdir(parents=True, exist_ok=True)
    allax = list(fig.axes)
    for letter, axs in groups.items():
        state = [(a, a.get_visible()) for a in allax]; legs = [(l, l.get_visible()) for l in fig.legends]
        for a in allax:
            if a not in axs: a.set_visible(False)
        for l in fig.legends: l.set_visible(False)
        fig.canvas.draw(); r = fig.canvas.get_renderer()
        bb = Bbox.union([a.get_tightbbox(r) for a in axs]).transformed(fig.dpi_scale_trans.inverted()).padded(0.06)
        w = savefig(fig, out / f"ms_{stem}{letter}.png", dpi=300, bbox_inches=bb)
        for a, v in state: a.set_visible(v)
        for l, v in legs: l.set_visible(v)
    print(f"panels: {len(groups)} -> {out}")


# ----------------------------------------------------------------------------------------------------------------------
def fig2(df):
    use_k("fig2")
    # cross-section panel = hand-edited SVG (figures/fig2_extra/..._edited.svg) rasterised at 200 dpi:
    #   rsvg-convert -d 200 -p 200 -b white Reaction_45_IS_crosssection_yz_edited.svg -o Reaction_45_IS_crosssection_yz_edited.png
    XSEC = FIG / "fig2_extra/Reaction_45_IS_crosssection_yz_edited.png"
    # Manual layout in inches so that the NMAE panel (a, including its category labels) spans exactly the same width as b + c.
    W = 14.0; L, R = 0.15, W - 0.10; gap = 0.30
    imb = mpimg.imread(UMAP / "project_Reaction_45_IS_top50.png"); imt = mpimg.imread(UMAP / "config_grid_errors_Reaction_45_IS_topview.png")
    imx = mpimg.imread(XSEC)
    ar_b = imb.shape[0] / imb.shape[1]; vgap = 0.10
    # b and the two c images keep a common-ish pixel scale: c column = cross-section width (widest); top view is narrower, right-aligned.
    pb, wt_px, ht_px, wx_px, hx_px = imb.shape[1], imt.shape[1], imt.shape[0], imx.shape[1], imx.shape[0]
    sb = 1.0
    for _ in range(50):   # solve for s_b: wb + wc = R-L-gap with s_c chosen so the c column is exactly as tall as b
        wb = pb * sb; hb = imb.shape[0] * sb; sc = (hb - vgap) / (ht_px + hx_px); wc = wx_px * sc
        sb *= (R - L - gap) / (wb + wc)
    wb = pb * sb; hb = imb.shape[0] * sb; sc = (hb - vgap) / (ht_px + hx_px); wc = wx_px * sc
    print(f"fig2 raster scales (in/px): UMAP b {sb:.5f}, c column {sc:.5f}")
    ha, xl_pad, top_pad, mid = 4.3, 1.2, 0.5, 0.35
    H = top_pad + ha + xl_pad + mid + hb + 0.05
    fig = plt.figure(figsize=(W, H))
    def pos(x, y_top, w, h):  # inches (from top-left) -> figure fraction rect
        return [x / W, 1 - (y_top + h) / H, w / W, h / H]
    d = by_cat(df, "nmae_norm_pct")
    ax = fig.add_axes(pos(L + 3.0, top_pad, R - L - 3.0, ha))
    violins_h(ax, d, ORDER)
    ax.set_yticks(range(len(ORDER), 0, -1)); ax.set_yticklabels([NAME[c] for c in ORDER], fontsize=sz("tick"))
    ax.set_xlabel("NMAE (%)", fontsize=sz("label")); ax.set_xlim(left=0); ax.tick_params(axis="x", labelsize=sz("tick"))
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    # shift a so the left edge of its y tick labels coincides with the left edge of b
    fig.canvas.draw(); rend = fig.canvas.get_renderer()
    lab_left = min(t.get_window_extent(rend).x0 for t in ax.get_yticklabels()) / fig.dpi          # inches from fig left
    frame_left = ax.get_window_extent(rend).x0 / fig.dpi
    new_left = L + (frame_left - lab_left)
    ax.set_position(pos(new_left, top_pad, R - new_left, ha))
    fig.text(L / W, 1 - (top_pad - 0.05) / H, "a", fontsize=sz("panel"), fontweight="bold", va="bottom", ha="left")
    y2 = top_pad + ha + xl_pad + mid
    axb = fig.add_axes(pos(L, y2, wb, hb)); _img(axb, UMAP / "project_Reaction_45_IS_top50.png"); panel(axb, "b", dx=0.0, dy=0.995)
    sch = mpimg.imread(FIG / "schematics/Reaction45_IS.png")       # ball-and-stick schematic of Reaction_45_IS, bottom-left of the UMAP frame
    axs = axb.inset_axes([0.065, 0.085, 0.27, 0.27 * sch.shape[0] / sch.shape[1] * wb / hb]); axs.imshow(sch); axs.axis("off")
    xc = R - wc
    wtop = wt_px * sc
    axc1 = fig.add_axes(pos(R - wtop, y2, wtop, ht_px * sc)); _img(axc1, UMAP / "config_grid_errors_Reaction_45_IS_topview.png"); panel(axc1, "c", dx=0.0, dy=0.995)
    axc2 = fig.add_axes(pos(xc, y2 + ht_px * sc + vgap, wc, hx_px * sc)); _img(axc2, XSEC)
    out = savefig(fig, FIG / "ms_fig2.png", dpi=300, bbox_inches="tight"); save_panels(fig, {"a": [ax], "b": [axb], "c": [axc1, axc2]}, "fig2"); plt.close(fig)
    tab = df.groupby("category").nmae_norm_pct.agg(["median", "min", "max", "count"]).reindex(ORDER)
    top = df.loc[df.nmae_norm_pct.idxmax()]
    print("fig2", out); print(tab.round(3).to_string()); print("highest NMAE:", top["name"], round(top.nmae_norm_pct, 3), "%",
                                                                 "| highest raw NMAE:", df.loc[df.nmae_raw_pct.idxmax(), "name"])


# ----------------------------------------------------------------------------------------------------------------------
def load_poscar_z(name):
    lines = (REPO / f"dft_gt/{name}/CONTCAR").read_text().splitlines()
    scale = float(lines[1]); cell = np.array([[float(x) for x in lines[i].split()] for i in (2, 3, 4)]) * scale
    el, cnt = lines[5].split(), [int(x) for x in lines[6].split()]
    off = 8 if lines[7].lower().startswith("s") else 7
    frac = np.array([[float(x) for x in l.split()[:3]] for l in lines[off + 1: off + 1 + sum(cnt)]])
    symbols = np.repeat(el, cnt)
    return symbols, frac[:, 2] * cell[2, 2]


def fig3(df):
    use_k("fig3")
    fig = plt.figure(figsize=(16, 13)); G = {}
    gs = fig.add_gridspec(2, 2, hspace=0.30, wspace=0.28)
    # a: dipole error
    ax = fig.add_subplot(gs[0, 0]); cats = [c for c in ORDER if c != "CuO/Cu Bulk"]
    violins_h(ax, by_cat(df, "abs_dmu"), cats)
    ax.set_yticks(range(len(cats), 0, -1)); ax.set_yticklabels([NAME[c] for c in cats], fontsize=sz("tick"))
    ax.set_xlabel("Dipole moment prediction error (Debye)", fontsize=sz("label")); ax.set_xlim(left=0); ax.tick_params(axis="x", labelsize=sz("tick"))
    ax.grid(axis="x", linestyle="--", alpha=0.45); panel(ax, "a", dx=-0.42); G["a"] = [ax]
    # b: planar dq(z) of the worst slab
    name = df.loc[df.abs_dmu.idxmax(), "name"]
    pr = pd.read_csv(FIG / f"dipole_profile_{name}.csv")
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(pr.z_rel_A, pr.dq_new, color="#3b4f8c", lw=2); ax.fill_between(pr.z_rel_A, 0, pr.dq_new, color="#3b4f8c", alpha=0.12)
    ax.axhline(0, color="k", lw=0.6)
    sym, zz = load_poscar_z(name); zc = zz[sym == "Cu"].min(); y0 = 0.0
    ax.axvline(0, color="k", lw=1.0, ls="--", zorder=1)
    for s, c in (("Cu", "#c98230"), ("O", "#ff0d0d")):
        m = sym == s; ax.scatter(zz[m] - zc, np.full(m.sum(), y0), s=70, color=c, edgecolors="k", linewidths=0.6, zorder=3)
    ax.set_xlim(-5, pr.z_rel_A.max()); ax.set_xlabel(r"Relative $z$ position (Å)", fontsize=sz("label"))
    ax.set_ylabel(r"$\Delta q(z)$ (e per plane)", fontsize=sz("label")); ax.tick_params(labelsize=sz("tick"))
    panel(ax, "b", dx=-0.25); G["b"] = [ax]
    # c: Bader charge error, matched all-electron reference (AECCAR0 + valence density on both GT and ML sides), mleds GT, 511 structures
    bd = pd.read_csv(REV / "results/bader/per_structure.csv").set_index("name")
    df2 = df.set_index("name").join(bd[["mae_refm", "max_refm", "mae_noref", "max_noref"]]).rename(columns={"mae_refm": "mae_all", "max_refm": "max_all"}).reset_index()
    ax = fig.add_subplot(gs[1, 0]); violins_h(ax, by_cat(df2, "mae_all"), ORDER)
    ax.set_yticks(range(len(ORDER), 0, -1)); ax.set_yticklabels([NAME[c] for c in ORDER], fontsize=sz("tick"))
    ax.set_xlabel("Bader charge prediction error (e/atom)", fontsize=sz("label")); ax.set_xlim(left=0); ax.tick_params(axis="x", labelsize=sz("tick"))
    ax.grid(axis="x", linestyle="--", alpha=0.45); panel(ax, "c", dx=-0.42); G["c"] = [ax]
    # d: C|C Bader dividing surface (matched all-electron reference) of the structure with the largest SINGLE-ATOM error;
    #    crop of figures/bader_boundary_shift_<tag>.png made by 33_bader_boundary.py --tag <tag>.
    #    Backup panel (saved only in figures/panels/fig3/): the structure with the largest MEAN error (top of panel c).
    def draw_d(ax, nm):
        png = FIG / f"bader_boundary_shift_{nm.lower()}.png"
        if png.exists():
            im = mpimg.imread(png)[..., :3].mean(2); d = im < 0.25
            rr = np.where(d.sum(1) > 0.6 * im.shape[1])[0]; cc = np.where(d.sum(0) > 0.6 * im.shape[0])[0]
            r0, r1, c0, c1 = rr[rr < rr.mean()].max() + 1, rr[rr > rr.mean()].min(), cc[cc < cc.mean()].max() + 1, cc[cc > cc.mean()].min()
            _img(ax, png, crop=(r0, r1, c0, c1), extent=(-2.4, 2.4, -2.4, 2.4))
        else:
            ax.text(0.5, 0.5, f"boundary figure for {nm} pending\n(33_run_boundary.sh)", transform=ax.transAxes, ha="center")
        ax.set_xlabel(r"along C$-$C (Å)", fontsize=sz("label")); ax.set_ylabel("toward O (Å)", fontsize=sz("label")); ax.tick_params(labelsize=sz("tick"))
        ax.set_xticks([-2, -1, 0, 1, 2]); ax.set_yticks([-2, -1, 0, 1, 2])
        ax.legend(handles=[Patch(color="#f4a6a0", label="stays in C(O,H)"), Patch(color="#a9c8ec", label="stays in C(surf)"),
                           Patch(color="#ffd54f", label="reassigned"), plt.Line2D([0], [0], color="#b22222", lw=2.5, label="GT surface"),
                           plt.Line2D([0], [0], color="#1f3a93", lw=2.5, ls="--", label="ML surface")], loc="lower left", fontsize=sz("note"),
                  framealpha=0.9, borderpad=0.3, labelspacing=0.25)
        panel(ax, "d", dx=-0.25)
    worst = df2.loc[df2.max_all.idxmax()]; mean_worst = df2.loc[df2.mae_all.idxmax()]
    ax = fig.add_subplot(gs[1, 1]); draw_d(ax, worst["name"]); G["d"] = [ax]
    save_panels(fig, G, "fig3")                      # plain (matplotlib-native) panels a-d
    # Main figure: panels b and d are the hand-edited versions with the configuration schematics inserted
    # (figures/fig3_extra/ms_fig3{b,d}_with_config.svg, rasterised: rsvg-convert -d 300 -p 300 -b white X.svg -o X.png), placed exactly
    # where the native panels are (same tight box + padding as the panel export).
    fig.canvas.draw(); rend = fig.canvas.get_renderer(); Wf, Hf = fig.get_size_inches()
    for letter in ("b", "d"):
        png = FIG / f"fig3_extra/ms_fig3{letter}_with_config.png"
        if not png.exists(): continue
        a_ = G[letter][0]; bb = a_.get_tightbbox(rend).transformed(fig.dpi_scale_trans.inverted()).padded(0.06); a_.set_visible(False)
        o = fig.add_axes([bb.x0 / Wf, bb.y0 / Hf, bb.width / Wf, bb.height / Hf]); o.imshow(mpimg.imread(png), aspect="auto"); o.axis("off")
    out = savefig(fig, FIG / "ms_fig3.png", dpi=300, bbox_inches="tight"); plt.close(fig)
    figb = plt.figure(figsize=(16, 13)); gsb = figb.add_gridspec(2, 2, hspace=0.30, wspace=0.28); axb = figb.add_subplot(gsb[1, 1]); draw_d(axb, mean_worst["name"])
    save_panels(figb, {f"d_backup_{mean_worst['name']}": [axb]}, "fig3"); plt.close(figb)
    w2 = df2.loc[df2.mae_all.idxmax()]; print("fig3", out, "| worst dipole slab:", name, "| largest mean Bader error:", w2["name"], round(w2.mae_all, 4), "| Fig 3d shows:", worst["name"], "| largest single-atom:", df2.loc[df2.max_all.idxmax(), "name"], round(df2.max_all.max(), 3))
    print(df2.groupby("category")[["abs_dmu", "mae_all"]].median().reindex(ORDER).round(4).to_string())


# ----------------------------------------------------------------------------------------------------------------------
def vz_profile(run, c_fallback=None):
    z = np.load(run / "planar_potential.npz")
    ef = float([l for l in (run / "RESULT.txt").read_text().splitlines() if "E-fermi" in l][0].split()[2])
    vbar, c, fz = z["vbar"], float(z["c"]), z["frac_z"]
    return np.arange(vbar.size) * c / vbar.size, vbar - ef, c, fz


def fig4(df):
    use_k("fig4")
    fig = plt.figure(figsize=(16, 12)); G = {}
    gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.28)
    for (i, j), col, lab, letter in (((0, 0), "abs_dE", "Per-atom energy error (meV/atom)", "a"),
                                     ((1, 0), "force_mae_meV_A", r"Avg. force error (meV/Å)", "b"),
                                     ((0, 1), "wf_err", "Work function error (meV)", "c")):
        ax = fig.add_subplot(gs[i, j]); cats = ORDER[1:] if col == "wf_err" else ORDER
        d = by_cat(df, col)
        if col == "wf_err":   # both surface-normal ends of every slab, as in the manuscript
            d = {c: np.concatenate([df.loc[df.category == c, "wf_err_up"].dropna(), df.loc[df.category == c, "wf_err_lo"].dropna()]) for c in ORDER}
        d = {c: v[v > 0] for c, v in d.items()}
        violins_v(ax, d, cats, log=True); ax.set_ylabel(lab, fontsize=sz("label")); panel(ax, letter, dx=-0.2); G[letter] = [ax]
    ax = fig.add_subplot(gs[1, 1]); panel(ax, "d", dx=-0.2); G["d"] = [ax]
    name = "CuxO_Cu211_2x2xc_43"; gt, ml = REV / f"runs/wf_lvhar_s43/{name}/gt", REV / f"runs/wf_lvhar_s43/{name}/ml"   # same runs as Fig 4c: GT = non-SCF on the converged DFT density, ML = non-SCF on the ML density
    print("fig4d GT reference:", gt.name)
    if (gt / "planar_potential.npz").exists() and (ml / "planar_potential.npz").exists():
        spec = importlib.util.spec_from_file_location("pp", REV / "25_planar_potential.py"); pp = importlib.util.module_from_spec(spec); spec.loader.exec_module(pp)
        zg, vg, c, fz = vz_profile(gt); zm, vm, _, _ = vz_profile(ml)
        sym, za = load_poscar_z(name); z0 = za[sym == "Cu"].min()
        zr = zg - z0; zr = np.where(zr > c / 2, zr - c, zr); idx = np.argsort(zr)
        ax.axvspan(za.min() - z0, za.max() - z0, color="#f5e6d8", zorder=0)
        ax.plot(zr[idx], vg[idx], "k", lw=2, label="GT (DFT density)"); ax.plot(zr[idx], vm[idx], "--", color="#e03c31", lw=1.8, label="ML (non-SCF)")
        ax.axhline(0, color="0.4", ls=":", lw=0.8); ax.text(-6.2, 0.6, r"$E_F$", color="g", fontsize=sz("note"), va="bottom")
        for s, col in (("Cu", "#e69f00"), ("O", "#00a5a8")):
            m = sym == s; ax.plot(za[m] - z0, np.zeros(m.sum()), "|", color=col, ms=14, mew=2, label=f"{s} atom")
        vlg, vlm = pp.vacuum_levels(vg, c, fz), pp.vacuum_levels(vm, c, fz)
        print("vacuum levels GT", vlg, "ML", vlm)
        dup, dlo = vlm["v_upper"] - vlg["v_upper"], vlm["v_lower"] - vlg["v_lower"]
        print(f"fig4d {name}: dPhi upper {dup:+.3f} eV, lower {dlo:+.3f} eV (ML non-SCF minus GT non-SCF on the converged DFT density; same runs as Fig 4c); GT dipole step {vlg['step_A']:.2f} A vs ML {vlm['step_A']:.2f} A")
        ax.set_xlim(-6.5, 17.5); ax.set_ylim(-13.0, 12.5)   # extra room at the bottom for the 2-row legend
        ax.text(0.03, 0.80, rf"$\Delta\Phi$ = {dlo:+.2f} eV", transform=ax.transAxes, fontsize=sz("note"), color="#e03c31")
        ax.text(0.97, 0.91, rf"$\Delta\Phi$ = {dup:+.2f} eV", transform=ax.transAxes, fontsize=sz("note"), color="#e03c31", ha="right")
        cfg = FIG / "fig3_extra/CuxO_Cu211_2x2xc_43.png"      # configuration of this slab (same one as Fig. 3b), top-middle inset
        if cfg.exists():
            im = mpimg.imread(cfg); pos_ = ax.get_position(); w_ = 0.30
            h_ = w_ * im.shape[0] / im.shape[1] * (pos_.width * fig.get_figwidth()) / (pos_.height * fig.get_figheight())
            axi = ax.inset_axes([0.5 - w_ / 2, 0.985 - h_, w_, h_]); axi.imshow(im, aspect="auto"); axi.axis("off")
        ax.set_xlabel(r"Relative $z$ position (Å)", fontsize=sz("label")); ax.set_ylabel(r"$V(z) - E_F$ (eV)", fontsize=sz("label"))
        ax.legend(fontsize=sz("note"), loc="lower center", ncol=2, frameon=True, framealpha=0.9, bbox_to_anchor=(0.5, 0.0)); ax.tick_params(labelsize=sz("tick"))
    else:
        ax.text(0.5, 0.5, "V(z): pending 24_run_wf_lvhar.sh", transform=ax.transAxes, ha="center")
    out = savefig(fig, FIG / "ms_fig4.png", dpi=300, bbox_inches="tight"); save_panels(fig, G, "fig4"); plt.close(fig)
    t = df.groupby("category")[["abs_dE", "force_mae_meV_A", "wf_err"]].median().reindex(ORDER)
    print("fig4", out); print(t.round(2).to_string())
    print("overall median |dE|/atom %.2f meV, force MAE %.1f meV/A, WF %.0f meV" % (df.abs_dE.median(), df.force_mae_meV_A.median(), df.wf_err.median()))


# ----------------------------------------------------------------------------------------------------------------------
def load_scf() -> pd.DataFrame:
    rows = []
    for rd in sorted((REV / "runs/ml_scf_s43_aug").iterdir()):
        f = rd / "RESULT.txt"
        if not f.exists():
            continue
        kv = {l.split()[0]: l.split()[1] for l in f.read_text().splitlines() if len(l.split()) >= 2 and l.split()[0] in ("loops", "loops_cold")}
        rows.append(dict(name=rd.name, n_ml=int(kv["loops"]), n_cold=int(kv["loops_cold"])))
    sc = pd.DataFrame(rows)
    # bulk oxides/Cu: repeated with full PAW on-site occupancies (LMAXMIX=4; 35_run_bulk_lmx4_scfinit.sh), replaces the default-LMAXMIX runs
    b4 = REV / "results/bulk_lmx4_scfinit.csv"
    if b4.exists():
        b = pd.read_csv(b4).set_index("name")
        m = sc.name.isin(b.index)
        sc.loc[m, "n_ml"] = sc.loc[m, "name"].map(b.ml4); sc.loc[m, "n_cold"] = sc.loc[m, "name"].map(b.cold4)
    return sc


def load_gt_start() -> pd.DataFrame:
    """SCF iterations when the SCF starts from the converged DFT density (22_run_gt_start_scf.sh): RESULT.txt of finished runs; runs that crashed after SCF
    convergence (post-SCF force/stress stage) are taken from results/gt_start_recovered.csv (same count: SCF steps in OSZICAR = LOOP lines in OUTCAR)."""
    rows = {}
    for sub in ("gt_scf_init", "gt_scf_init_rerun"):
        for rd in sorted((REV / "runs" / sub).glob("*")) if (REV / "runs" / sub).is_dir() else []:
            f = rd / "RESULT.txt"
            if f.exists():
                kv = dict(l.split(None, 1) for l in f.read_text().splitlines() if len(l.split()) >= 2)
                rows[rd.name] = int(kv["loops"])
    rec = REV / "results/gt_start_recovered.csv"
    if rec.exists():
        for _, r in pd.read_csv(rec).iterrows():
            if r.converged == 1:
                rows.setdefault(r["name"], int(r.loops_gtstart))
    b4 = REV / "results/bulk_lmx4_scfinit.csv"
    if b4.exists():
        for _, r in pd.read_csv(b4).iterrows():
            rows[r["name"]] = int(r.gt4)
    return pd.DataFrame(dict(name=list(rows), n_gt=list(rows.values())))


def fig5(df):
    use_k("fig5")
    sc = load_scf().merge(df[["name", "category"]], on="name").merge(load_gt_start(), on="name", how="left")
    fig, ax = plt.subplots(figsize=(11, 7.6))
    ml = {c: sc.loc[sc.category == c, "n_ml"].to_numpy() for c in ORDER}; cold = {c: sc.loc[sc.category == c, "n_cold"].to_numpy() for c in ORDER}
    gt = {c: sc.loc[sc.category == c, "n_gt"].dropna().to_numpy() for c in ORDER}
    n = len(ORDER); off = 0.29; w = 0.27
    violins_h(ax, ml, ORDER, positions=[n - i + off for i in range(n)], width=w)
    violins_h(ax, gt, ORDER, positions=[n - i for i in range(n)], width=w, alpha=0.95, darken=0.5)
    violins_h(ax, cold, ORDER, positions=[n - i - off for i in range(n)], width=w, hatch="////")
    ax.set_yticks(range(n, 0, -1)); ax.set_yticklabels([NAME[c] for c in ORDER], fontsize=sz("tick"))
    ax.set_xlabel("SCF iterations", fontsize=sz("label")); ax.tick_params(axis="x", labelsize=sz("tick")); ax.set_xlim(left=0)
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    ax.legend(handles=[Patch(facecolor="0.8", edgecolor="k", lw=0.6, label="ML-initialized"),
                       Patch(facecolor="0.35", edgecolor="k", lw=0.6, label="DFT-density-initialized"),
                       Patch(facecolor="0.8", edgecolor="k", lw=0.6, hatch="////", label="Atomic superposition")],
              loc="lower right", fontsize=sz("note"), framealpha=0.9)
    out = savefig(fig, FIG / "ms_fig5.png", dpi=300, bbox_inches="tight"); save_panels(fig, {"": [ax]}, "fig5"); plt.close(fig)
    g = sc.groupby("category").agg(n=("name", "size"), n_gt_ok=("n_gt", "count"), ml_med=("n_ml", "median"), gt_med=("n_gt", "median"), cold_med=("n_cold", "median"))
    g["red_ml_%"] = 100 * (1 - g.ml_med / g.cold_med); g["red_gt_%"] = 100 * (1 - g.gt_med / g.cold_med)
    print("fig5", out, f"({len(sc)} structures, {int(sc.n_gt.notna().sum())} with DFT-density start)"); print(g.reindex(ORDER).round(1).to_string())
    print("overall median ML %.0f DFT-start %.0f cold %.0f  -> ML %.1f%%, DFT-start %.1f%% fewer" % (sc.n_ml.median(), sc.n_gt.median(), sc.n_cold.median(),
          100 * (1 - sc.n_ml.median() / sc.n_cold.median()), 100 * (1 - sc.n_gt.median() / sc.n_cold.median())))


# ----------------------------------------------------------------------------------------------------------------------
def within_rho(s, x, y):
    """Spearman of within-category ranks (as in 42_correlations.py)."""
    rx = s.groupby("category")[x].rank(pct=True); ry = s.groupby("category")[y].rank(pct=True)
    return spearmanr(rx, ry)[0]


DESC_LABEL = {"nmae_norm_pct": "NMAE (%)", "l1_err": r"$\int\,|\Delta\rho|\,\mathrm{d}V$ ($e$)", "L2_per_atom": r"$\|\Delta\rho\|_2$ per atom",
              "E_H_per_atom_meV": r"$E_\mathrm{H}$ per atom (meV)", "E2_HX_per_atom_meV": r"$E_\mathrm{H}+E_\mathrm{x}^{(2)}$ per atom (meV)",
              "s_pred_all": r"Density-weighted RDG $\langle s\rangle_\rho$", "s_pred_out": r"RDG, PAW spheres masked",
              "planar_abs_err": r"$A\,\int\,|\Delta\bar{\rho}(z)|\,\mathrm{d}z$ ($e$)", "planar_L2": r"planar-averaged $L_2$ error",
              "abs_dN_rel": r"$|\Delta N|/N$"}


def fig6(df, desc=None, tag=""):
    use_k("fig6")
    """Error vs density descriptor.  desc=None: for every property show the descriptor with the largest pooled Spearman |rho|
    among all candidates (NMAE, L1, L2, E_H, E_H+E_x^(2), RDG, planar-error, electron-count descriptors); desc=<col>: one
    descriptor for all four panels."""
    de = pd.read_csv(REV / "results/descriptors/descriptors_per_structure.csv")
    df = df.drop(columns=[c for c in de.columns if c not in ("name", "category", "n_atoms") and c in df.columns]).merge(
        de.drop(columns=["category", "n_atoms"]), on="name", how="left")
    cands = ["nmae_norm_pct", "l1_err", "L2_per_atom", "E_H_per_atom_meV", "E2_HX_per_atom_meV", "s_pred_all", "s_pred_out",
             "planar_abs_err", "planar_L2", "abs_dN_rel"]
    spec = [("abs_dmu", "Dipole error (D)", "a"), ("abs_dE", "Energy dev. (meV/atom)", "b"),
            ("force_mae_meV_A", "Force dev. (meV/Å)", "c"), ("wf_err", "Work function error (meV)", "d")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 11), gridspec_kw=dict(hspace=0.34, wspace=0.34)); G = {}
    for ax, (y, yl, letter) in zip(axes.ravel(), spec):
        G[letter] = [ax]
        s0 = df[cands + [y, "category"]].dropna()
        rank = {c: spearmanr(s0[c], s0[y])[0] for c in cands}
        x = desc or max(rank, key=lambda c: abs(rank[c]))
        s = s0[(s0[y] > 0) & (s0[x] > 0)]
        for c in ORDER:
            g = s[s.category == c]; ax.scatter(g[x], g[y], s=24, color=COLORS[c], edgecolors="white", linewidths=0.4, alpha=0.9, zorder=3)
        rp, rw = spearmanr(s[x], s[y])[0], within_rho(s, x, y)
        log = x not in ("s_pred_all", "s_pred_out")
        if log:
            ax.set_xscale("log"); ax.set_yscale("log")
            if np.log10(s[x].max() / s[x].min()) < 2.2:   # narrow range: 1-2-5 tick labels
                lo, hi = s[x].min(), s[x].max()
                tk = [m * 10.0 ** e for e in range(int(np.floor(np.log10(lo))) - 1, int(np.ceil(np.log10(hi))) + 1) for m in (1, 2, 5)]
                tk = [t for t in tk if lo / 1.3 <= t <= hi * 1.3]
                ax.set_xticks(tk); ax.set_xticklabels([f"{t:g}" for t in tk]); ax.minorticks_off()
                ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.text(0.04, 0.96, rf"$c_\mathrm{{S}}$ = {rp:.2f}" "\n" rf"within cat. {rw:.2f}" "\n" f"$n$ = {len(s)}", transform=ax.transAxes, va="top",
                fontsize=sz("note"), bbox=dict(boxstyle="round", fc="white", ec="0.6", alpha=0.9))
        ax.set_xlabel(DESC_LABEL[x], fontsize=sz("label")); ax.set_ylabel(yl, fontsize=sz("label")); ax.tick_params(labelsize=sz("tick"))
        if not log:
            ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25); panel(ax, letter, dx=-0.22)
        top3 = sorted(rank, key=lambda c: -abs(rank[c]))[:3]
        print(f"fig6{letter}{tag}: {y:16s} best = {x:20s} pooled {rp:.3f} within {rw:.3f} n={len(s)} | top3 pooled: " +
              ", ".join(f"{c} {rank[c]:.3f}" for c in top3))
    h = [plt.Line2D([], [], marker="o", ls="", color=COLORS[c], ms=11, label=NAME[c]) for c in ["Reaction", "Cu+Adsorbate", "Cu Coverage", "CuxO Surface", "Cu Metal Surface", "CuO/Cu Bulk"]]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=sz("note"), frameon=False, bbox_to_anchor=(0.5, -0.035))
    print("fig6", savefig(fig, FIG / f"ms_fig6{tag}.png", dpi=300, bbox_inches="tight"))
    if tag == "": save_panels(fig, G, "fig6")
    plt.close(fig)


if __name__ == "__main__":
    want = set(sys.argv[1:]) or {"2", "3", "4", "5", "6"}
    D = load_all()
    for k, f in (("2", fig2), ("3", fig3), ("4", fig4), ("5", fig5), ("6", fig6)):
        if k in want:
            f(D)
    if "6" in want:
        fig6(D, desc="E2_HX_per_atom_meV", tag="_E2")   # one descriptor (E_H+E_x2) on all panels, for comparison
