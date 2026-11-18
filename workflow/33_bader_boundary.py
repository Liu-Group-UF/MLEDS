#!/usr/bin/env python3
"""Shift of the C|C Bader dividing surface, ML density vs ground truth, with the ALL-ELECTRON reference partition.

Frame: data/mleds.  GT = valence CHGCAR of dft_gt/NAME; ML = seed-43
full-grid prediction (seed 43) rescaled to the GT electron count.  AECCAR0 (PAW core density, structure-only) comes from the
NELM=1 LAECHG run runs/aeccar/NAME (30_aeccar0.sh), in the same centred frame.
Both sides use the same construction  REF = AECCAR0 + valence density;  `bader CHGCAR -ref REF -p sel_atom C1 C2` gives the
voxel basins of the two carbons (the matched construction removes the reference-mismatch floor).
Basins are sliced in the C-C-O plane; dq_C (ML minus GT) are the integrated valence charges of ACF.dat.

Usage: python 33_bader_boundary.py --names Reaction_46_FS Reaction_46_TS
"""
from __future__ import annotations

import argparse
import os
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.ndimage import map_coordinates

from common import REPO, REV, read_chgcar_density, GT_DIR

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "py-scripts"))
import mleds_utils as B  # noqa: E402
import plot_style  # noqa: E402
from plot_style import savefig  # noqa: E402
from ase.io import read as ase_read  # noqa: E402

CUBES = REPO / "evaluation_results/fullgrid_s43/cubes"
BADER = os.environ.get("BADER_EXE", "bader")
FIG = REV / "figures"


def run_basins(density: np.ndarray, core: np.ndarray, ref: Path, carbons: list[int], work: Path):
    work.mkdir(parents=True, exist_ok=True)
    B.write_chgcar_for_bader(density, ref, work / "CHGCAR")
    B.write_chgcar_for_bader(density + core, ref, work / "REF")   # all-electron reference = AECCAR0 + valence
    r = subprocess.run([BADER, "CHGCAR", "-ref", "REF", "-p", "sel_atom", *map(str, carbons)], cwd=work, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"bader failed: {r.stdout[-500:]} {r.stderr[-500:]}")
    from ase.calculators.vasp import VaspChargeDensity
    lab = np.zeros(density.shape)
    for sign, c in zip((1, -1), carbons):
        b = np.asarray(VaspChargeDensity(filename=str(work / f"BvAt{c:04d}.dat")).chg[-1], dtype=np.float64)
        lab[b > 0] = sign
    # per-atom charges (valence electrons assigned to each Bader volume)
    q = {}
    for ln in (work / "ACF.dat").read_text().splitlines():
        p = ln.split()
        if len(p) >= 5 and p[0].isdigit():
            q[int(p[0])] = float(p[4])
    return lab, q


def load_case(name: str):
    ref = GT_DIR / name / "CHGCAR"
    cell, gt = read_chgcar_density(ref)
    dV = abs(np.linalg.det(cell)) / gt.size
    n_gt = gt.sum() * dV
    new = np.asarray(np.load(CUBES / f"{name}.npy"), dtype=np.float64)
    new = new[..., 0] if new.ndim == 4 else new
    _, core = read_chgcar_density(REV / "runs/aeccar" / name / "AECCAR0")
    assert new.shape == gt.shape == core.shape, (new.shape, gt.shape, core.shape)
    ref_v3 = np.load(REPO / "data/mleds" / f"{name}.npy", mmap_mode="r")
    ref_v3 = np.asarray(ref_v3[..., 0] if ref_v3.ndim == 4 else ref_v3)
    print(f"{name}: max|GT(CHGCAR) - GT(mleds)| = {np.abs(gt - ref_v3).max():.2e} e/A^3 (frame check); "
          f"core electrons = {core.sum() * dV:.1f}")
    new *= n_gt / (new.sum() * dV)
    return ref, cell, gt, new, core


def slice_frame(ref: Path, carbons0: list[int]):
    at = ase_read(str(ref.parent / "POSCAR"))
    cell = np.asarray(at.cell)
    sym = at.get_chemical_symbols()
    frac = at.get_scaled_positions(wrap=True)
    O = [i for i, s in enumerate(sym) if s == "O"]
    H = [i for i, s in enumerate(sym) if s == "H"]
    d = lambda i, j: np.linalg.norm(((frac[i] - frac[j] + 0.5) % 1.0 - 0.5) @ cell)
    cA, cB = sorted(carbons0, key=lambda c: d(c, O[0]))  # cA = carbon bonded to O ("C(O,H)"), cB = other ("C(surf)")
    pA = frac[cA] @ cell
    mic = lambda i, j: ((frac[i] - frac[j] + 0.5) % 1.0 - 0.5) @ cell   # minimum-image vector j -> i
    pB = pA + mic(cB, cA)
    mid = 0.5 * (pA + pB)
    u = pB - pA; u /= np.linalg.norm(u)
    toO = pA + mic(O[0], cA) - mid
    v = toO - (toO @ u) * u; v /= np.linalg.norm(v)
    marks = []
    for idx, lab, col in [(cA, "C(O,H)", "w"), (cB, "C(surf)", "w"), (O[0], "O", "cyan")] + [(h, "H", "yellow") for h in H]:
        pt = pA + mic(idx, cA) - mid
        marks.append((pt @ u, pt @ v, np.linalg.norm(pt - (pt @ u) * u - (pt @ v) * v), lab, col))
    return cell, mid, u, v, cA, cB, marks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", default=["Reaction_46_FS", "Reaction_46_TS"])
    ap.add_argument("--half-window", type=float, default=2.4)
    ap.add_argument("--n", type=int, default=341)
    ap.add_argument("--tag", default="s43", help="output name figures/bader_boundary_shift_<tag>.*")
    a = ap.parse_args()
    L, n = a.half_window, a.n
    s = np.linspace(-L, L, n)
    cmap = ListedColormap([(1, 1, 1, 0), "#f4a6a0", "#a9c8ec", "#ffd54f", "#9ad29a"])
    fs = plot_style.FONTSIZE
    fig, axes = plt.subplots(1, len(a.names), figsize=(7.2 * len(a.names), 7.2), squeeze=False)
    summary = []
    with tempfile.TemporaryDirectory(prefix="bader_bnd_") as tmp:
        tmp = Path(tmp)
        for c, name in enumerate(a.names):
            ref, cell, gt, new, core = load_case(name)
            sym = ase_read(str(ref.parent / "POSCAR")).get_chemical_symbols()
            C0 = [i for i, x in enumerate(sym) if x == "C"]
            assert len(C0) == 2, f"{name}: expected 2 carbons"
            cell, mid, u, v, cA, cB, marks = slice_frame(ref, C0)
            carbons1 = [cA + 1, cB + 1]
            labg, qg = run_basins(gt, core, ref, carbons1, tmp / name / "gt")
            labp, qp = run_basins(new, core, ref, carbons1, tmp / name / "ml")
            pts = mid[None, None, :] + s[None, :, None] * u[None, None, :] + s[:, None, None] * v[None, None, :]  # [j(v), i(u), 3]
            f = (pts @ np.linalg.inv(cell)) % 1.0
            g = np.array(gt.shape)
            idx = np.round(f * g).astype(int) % g
            LG = labg[idx[..., 0], idx[..., 1], idx[..., 2]]
            LP = labp[idx[..., 0], idx[..., 1], idx[..., 2]]
            RG = map_coordinates(gt + core, (f * g).reshape(-1, 3).T, order=1, mode="grid-wrap").reshape(n, n)
            dqA, dqB = qp[cA + 1] - qg[cA + 1], qp[cB + 1] - qg[cB + 1]
            moved = int(((labp != 0) & (labg != 0) & (labp != labg)).sum())
            cat = np.zeros((n, n))
            cat[(LG == 1) & (LP == 1)] = 1; cat[(LG == -1) & (LP == -1)] = 2
            cat[(LG == 1) & (LP == -1)] = 3; cat[(LG == -1) & (LP == 1)] = 4
            ax = axes[0, c]
            ax.imshow(cat, origin="lower", extent=[-L, L, -L, L], cmap=cmap, vmin=-0.5, vmax=4.5,
                      interpolation="nearest", zorder=1)
            ax.contour(s, s, RG, levels=[0.5, 1, 2, 4, 8], colors="k", linewidths=0.6, alpha=0.4, zorder=2)
            ax.contour(s, s, np.ma.masked_where(LG == 0, LG), levels=[0], colors="#b22222", linewidths=2.6, zorder=4)
            ax.contour(s, s, np.ma.masked_where(LP == 0, LP), levels=[0], colors="#1f3a93", linewidths=2.6,
                       linestyles="--", zorder=4)
            for x, y, perp, lab, col in marks:
                if abs(x) <= L and abs(y) <= L and perp < 0.9:
                    ax.scatter([x], [y], c=col, s=160, edgecolors="k", zorder=6)
                    ax.text(x, y + 0.14, lab, ha="center", fontsize=24, fontweight="bold", zorder=7)
            ax.set_xlim(-L, L); ax.set_ylim(-L, L)
            ax.set_xlabel(r"along C$-$C ($\mathrm{\AA}$)", fontsize=28)
            ax.tick_params(labelsize=26)
            if c == 0:
                ax.set_ylabel(r"toward O ($\mathrm{\AA}$)", fontsize=28)
            else:
                ax.set_yticklabels([])
            summary.append((name, dqA, dqB, moved))
            print(f"{name}: dq C(O,H) {dqA:+.3f}  C(surf) {dqB:+.3f}  voxels switching carbon basin: {moved}", flush=True)
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    written = savefig(fig, FIG / f"bader_boundary_shift_{a.tag}.png", dpi=200)
    print("saved", *written)
    with open(FIG / f"bader_boundary_shift_{a.tag}.csv", "w") as fh:
        fh.write("name,dq_C_OH,dq_C_surf,voxels_switching\n")
        for r_ in summary:
            fh.write(f"{r_[0]},{r_[1]:.4f},{r_[2]:.4f},{r_[3]}\n")


if __name__ == "__main__":
    main()
