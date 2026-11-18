#!/usr/bin/env python3
"""Schematic: why Bader partitioning needs the AECCAR0 + AECCAR2 reference.

Model 1-D densities along a C-C bond (not computed from DFT). A toy 1-D Bader
partition (steepest ascent on the reference profile; each maximum is assigned to the
nearest nucleus, as the bader code does for non-nuclear maxima) is run on each so the
numbers shown are produced by the same algorithm, not drawn by hand.

  (a) pseudo-valence CHGCAR: no maxima at the nuclei, one broad bond maximum.
      A 2% ML error moves that maximum across the bond midpoint, and the whole bond
      charge changes owner.
  (b) AECCAR0 (core) + AECCAR2 (all-electron valence): cusps at the nuclei; the
      zero-flux point is the density minimum between them and barely moves.
  (c) the Henkelman workflow: basins from the all-electron reference, electrons from
      the valence density.

Usage: python 68_schematic_aeccar.py  ->  figures/schematic_aeccar_bader.{png,pdf,svg}
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from common import REPO, REV  # noqa: E402

sys.path.insert(0, str(REPO / "py-scripts"))
import plot_style  # noqa: E402,F401
from plot_style import NATURE_COLORS, savefig  # noqa: E402

X = np.linspace(-2.4, 2.4, 4801)
DX = X[1] - X[0]
ATOMS = np.array([-0.70, 0.70])  # C1, C2 (bond 1.40 A)
R_AUG = 0.55  # augmentation-sphere radius used for shading


def g(x, c, w):
    return np.exp(-((x - c) / w) ** 2)


def pseudo_valence(asym: float) -> np.ndarray:
    """Smooth PAW pseudo density: outer lobes + broad bond charge, flat at the nuclei."""
    rho = 0.95 * g(X, 0.0 + asym, 0.55)  # bond charge; asym shifts its maximum
    for a, s in zip(ATOMS, (-1, 1)):
        rho += 0.55 * g(X, a + s * 0.45, 0.45)  # back lobes
        rho += 0.25 * g(X, a, 0.40)  # weak, smooth core-region part
    return rho


def one_center_correction() -> np.ndarray:
    """AECCAR2 - CHGCAR inside the spheres: sharper all-electron valence, charge-neutral."""
    c = np.zeros_like(X)
    for a in ATOMS:
        sharp, broad = g(X, a, 0.45), g(X, a, 0.90)
        c += 4.0 * sharp - 0.5 * 4.0 * sharp.sum() / broad.sum() * broad
    return c


def core() -> np.ndarray:
    """AECCAR0: frozen C 1s^2 core, strongly peaked at each nucleus."""
    zeta = 10.8  # 1/A
    return sum(2 * zeta ** 3 / np.pi * np.exp(-2 * zeta * np.abs(X - a)) for a in ATOMS)


def bader_1d(ref: np.ndarray, val: np.ndarray, total: float) -> tuple[np.ndarray, np.ndarray]:
    """Steepest-ascent basins on `ref`; integrate `val` (scaled to `total` e) per atom."""
    n = ref.size
    owner_of_max = {}
    label = np.empty(n, dtype=int)
    for i in range(n):
        j = i
        while True:
            lft = ref[j - 1] if j > 0 else -np.inf
            rgt = ref[j + 1] if j < n - 1 else -np.inf
            if lft <= ref[j] >= rgt:
                break
            j = j - 1 if lft > rgt else j + 1
        if j not in owner_of_max:
            owner_of_max[j] = int(np.argmin(np.abs(ATOMS - X[j])))  # nearest nucleus
        label[i] = owner_of_max[j]
    scale = total / (val.sum() * DX)
    q = np.array([val[label == k].sum() * DX * scale for k in range(len(ATOMS))])
    boundary = X[np.argmax(np.diff(label) != 0)] if (np.diff(label) != 0).any() else np.nan
    return q, boundary


def main() -> None:
    # DFT: nearly symmetric C-C bond whose maximum leans 0.01 A toward C1.
    # ML: an antisymmetric error peaking at 3% of the bond maximum tips it toward C2.
    ps_dft = pseudo_valence(-0.01)
    err = 0.03 * 0.95 / 0.4289 * (X / 0.55) * g(X, 0, 0.55)
    ps_ml = ps_dft + err
    corr = one_center_correction()
    ae_dft = core() + ps_dft + corr
    ae_ml = core() + ps_ml + corr  # AECCAR0 + ML valence (ML error carried along)

    nval = 8.0  # two C, 4 valence e each
    q_ps_dft, b_ps_dft = bader_1d(ps_dft, ps_dft, nval)
    q_ps_ml, b_ps_ml = bader_1d(ps_ml, ps_ml, nval)
    q_ae_dft, b_ae_dft = bader_1d(ae_dft, ps_dft, nval)
    q_ae_ml, b_ae_ml = bader_1d(ae_ml, ps_ml, nval)
    print(f"pseudo ref : DFT C1/C2 = {q_ps_dft.round(2)}  ML = {q_ps_ml.round(2)}  "
          f"boundary {b_ps_dft:+.2f} -> {b_ps_ml:+.2f}")
    print(f"AE ref     : DFT C1/C2 = {q_ae_dft.round(2)}  ML = {q_ae_ml.round(2)}  "
          f"boundary {b_ae_dft:+.3f} -> {b_ae_ml:+.3f}")
    dq_ps = abs(q_ps_ml[0] - q_ps_dft[0])
    dq_ae = abs(q_ae_ml[0] - q_ae_dft[0])

    c_dft, c_ml, c_core, c_ae = "black", NATURE_COLORS[0], NATURE_COLORS[3], NATURE_COLORS[2]
    fig = plt.figure(figsize=(15, 9.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.55], hspace=0.45, wspace=0.28)
    axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[1, :])

    def nuclei(ax):
        for a in ATOMS:
            ax.axvspan(a - R_AUG, a + R_AUG, color="0.92", zorder=0)
            ax.axvline(a, color="0.45", lw=0.8, ls=":", zorder=1)
        top = ax.secondary_xaxis("top")  # nucleus labels on the top edge, clear of legends
        top.set_xticks(ATOMS, ["C1", "C2"])
        top.tick_params(length=0, labelsize=15)

    def boundary_marks(ax, pairs, y0, y1):
        for b, c in pairs:
            ax.plot([b, b], [y0, y1], color=c, lw=1.8, zorder=3)

    # (a) pseudo-valence CHGCAR
    axa.plot(X, ps_dft, color=c_dft, lw=2.2, label="DFT CHGCAR")
    axa.plot(X, ps_ml, color=c_ml, lw=2.0, ls="--", label="ML prediction")
    nuclei(axa)
    boundary_marks(axa, ((b_ps_dft, c_dft), (b_ps_ml, c_ml)), 0, 1.08)
    axa.text(b_ps_dft, 1.10, "DFT\nboundary", ha="center", va="bottom", fontsize=12, color=c_dft)
    axa.text(b_ps_ml, 1.10, "ML\nboundary", ha="center", va="bottom", fontsize=12, color=c_ml)
    i_max = int(np.argmax(ps_dft))
    axa.annotate("bond maximum (no maxima at nuclei)", xy=(X[i_max], ps_dft[i_max]),
                 xytext=(-2.3, 1.36), fontsize=12.5,
                 arrowprops=dict(arrowstyle="->", lw=1.0, connectionstyle="arc3,rad=-0.2"))
    axa.text(0.0, 0.08, f"3% error moves the zero-flux\nboundary across the bond:\n"
             f"$|\\Delta q_{{C1}}|$ = {dq_ps:.1f} e", ha="center", fontsize=13,
             bbox=dict(boxstyle="round", fc="white", ec=c_ml))
    axa.set_ylim(0, 1.48)
    axa.set_xlim(X[0], X[-1])
    axa.set_xlabel("Position along C–C bond (Å)")
    axa.set_ylabel(r"$\tilde\rho$ (e Å$^{-3}$, model)")
    axa.set_title("(a) Zero-flux boundary from pseudo-valence CHGCAR", loc="left", fontsize=17,
                  pad=30)
    axa.legend(loc="center right", bbox_to_anchor=(1.0, 0.68), fontsize=12.5)

    # (b) all-electron reference
    axb.semilogy(X, core(), color=c_core, lw=1.6, label="AECCAR0 (core)")
    axb.semilogy(X, ps_dft + corr, color=c_ae, lw=1.6, label="AECCAR2 (AE valence)")
    axb.semilogy(X, ae_dft, color=c_dft, lw=2.2, label="AECCAR0 + AECCAR2")
    axb.semilogy(X, ae_ml, color=c_ml, lw=2.0, ls="--", label="AECCAR0 + ML")
    nuclei(axb)
    boundary_marks(axb, ((b_ae_dft, c_dft), (b_ae_ml, c_ml)), 1e-2, 20)
    axb.text(0.0, 25, "DFT ≈ ML\nboundary", ha="center", va="bottom", fontsize=11.5,
             bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    axb.text(0.0, 0.03, f"density rises toward each nucleus,\nso the zero-flux boundary stays put:\n"
             f"$|\\Delta q_{{C1}}|$ = {dq_ae:.2f} e", ha="center", fontsize=13,
             bbox=dict(boxstyle="round", fc="white", ec=c_ml))
    axb.set_ylim(1e-2, 3e5)  # headroom above the core peaks for the legend
    axb.set_xlim(X[0], X[-1])
    axb.set_xlabel("Position along C–C bond (Å)")
    axb.set_ylabel(r"$\rho$ (e Å$^{-3}$, model, log)")
    axb.set_title("(b) Zero-flux boundary from AECCAR0 + AECCAR2", loc="left", fontsize=17, pad=30)
    axb.legend(loc="upper center", ncol=2, fontsize=11.5, handlelength=1.6, columnspacing=1.0)

    # (c) workflow
    axc.set_xlim(0, 100)
    axc.set_ylim(0, 40)
    axc.axis("off")
    axc.set_title("(c) Recommended workflow: reference sets the boundaries, CHGCAR supplies the electrons", loc="left", fontsize=17)

    def box(x, y, w, h, text, ec):
        axc.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6", fc="white",
                                     ec=ec, lw=1.8))
        axc.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=13.5)

    def arrow(x0, y0, x1, y1):
        axc.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=18,
                                      lw=1.6, color="0.25"))

    box(1, 26, 22, 10, "AECCAR0\nfrozen core (POTCAR)", c_core)
    box(1, 3, 22, 10, "AECCAR2\nall-electron valence", c_ae)
    box(33, 14.5, 22, 11, "AECCAR0 + AECCAR2\n(chgsum.pl)\n→ zero-flux boundaries", c_dft)
    box(1 + 33 + 33, 26, 30, 10, "CHGCAR (DFT) or ML density\nvalence electrons to count", c_ml)
    box(67, 3, 30, 10, "bader CHGCAR -ref CHGCAR_sum\ncount valence e in each basin", c_dft)
    arrow(24.5, 31, 32, 22)
    arrow(24.5, 8, 32, 18)
    arrow(56.5, 18, 66, 9)
    arrow(82, 25, 82, 14.5)
    axc.text(45, 3, "ML: AECCAR0 depends only on geometry + POTCAR,\n"
             "so it can be paired with a predicted density", ha="center", fontsize=12.5,
             style="italic", color="0.3")

    fig.text(0.5, 0.005, "Schematic with model 1-D densities; charges from a 1-D Bader partition "
             "of these profiles.", ha="center", fontsize=11, color="0.4")
    out = REV / "figures" / "schematic_aeccar_bader.png"
    print("saved", savefig(fig, out, dpi=300, bbox_inches="tight"))


if __name__ == "__main__":
    main()
