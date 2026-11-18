#!/usr/bin/env python3
"""Planar-integrated density error along the surface normal and its cumulative z-dipole.

GT = data/mleds density; prediction = full-grid output of the trained checkpoint, rescaled to the GT electron count
(same convention as 15_evaluate_density.py).

  dq(z)      = (rho_ML - rho_GT) planar-integrated per grid plane, electrons per plane (dz = h/nz)
  mu_z(z')   = DEBYE * sum_{z<=z'} dq(z) (z - z_c)      cumulative dipole error, z_c = GT electronic centre
The last value of mu_z(z) is the d_mu_z of per_structure.csv (checked at run time).

Usage: python 63_dipole_profile.py [--name CuxO_Cu211_2x2xc_43]  (default: structure with the largest |d_mu_z|)
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import DEBYE_PER_EA, REPO, REV, unwrapped_z, GT_DIR

sys.path.insert(0, str(REPO / "py-scripts"))
import plot_style  # noqa: E402
from plot_style import NATURE_PALETTE as P, savefig  # noqa: E402
from ase.data.colors import jmol_colors  # noqa: E402
from ase.data import atomic_numbers  # noqa: E402

V3 = REPO / "data/mleds"
CUBES = REPO / "evaluation_results/fullgrid_s43/cubes"
FIG = REV / "figures"
PS = REV / "results/eval/s43/per_structure.csv"


def largest_name() -> str:
    import csv
    rows = [r for r in csv.DictReader(open(PS)) if r.get("d_mu_z_D")]
    return max(rows, key=lambda r: abs(float(r["d_mu_z_D"])))["name"]


def load(name: str):
    gt = np.load(V3 / f"{name}.npy", mmap_mode="r")
    gt = np.asarray(gt[..., 0] if gt.ndim == 4 else gt, dtype=np.float64)
    at = pickle.load(open(V3 / f"{name}_atoms.pkl", "rb"))
    cell = np.array(at.cell)
    new = np.asarray(np.load(CUBES / f"{name}.npy"), dtype=np.float64)
    new = new[..., 0] if new.ndim == 4 else new
    return at, cell, gt, new


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=None)
    ap.add_argument("--ref-element", default="Cu")
    a = ap.parse_args()
    name = a.name or largest_name()
    at, cell, gt, new = load(name)
    assert new.shape == gt.shape, (new.shape, gt.shape)
    vol = abs(np.linalg.det(cell))
    normal = np.cross(cell[0], cell[1]); area = float(np.linalg.norm(normal)); normal /= area
    h = float(abs(cell[2] @ normal)); nz = gt.shape[2]; dz = h / nz
    dV = vol / gt.size
    n_gt = gt.sum() * dV
    new = new * (n_gt / (new.sum() * dV))

    pg, pn = (x.mean(axis=(0, 1)) for x in (gt, new))
    z, shift = unwrapped_z(pg, h)
    pg, pn = (np.roll(x, shift) for x in (pg, pn))
    z_c = float((pg * z).sum() / pg.sum())
    out = {}
    for tag, pm in (("new", pn),):
        dq = (pm - pg) * area * dz
        mu = np.cumsum(dq * (z - z_c)) * DEBYE_PER_EA
        out[tag] = (dq, mu)
        print(f"{name} {tag}: d_mu_z = {mu[-1]:+.3f} D   max|dq| = {np.abs(dq).max():.4f} e/plane  "
              f"sum dq = {dq.sum():+.2e}")

    # atoms projected on the same (cut-shifted) axis; z = 0 at the lowest reference-element atom
    frac = at.get_scaled_positions(wrap=True)
    z_at = ((frac[:, 2] + shift / nz) % 1.0) * h
    sym = np.array(at.get_chemical_symbols())
    ref = sym == a.ref_element
    z0 = z_at[ref].min() if ref.any() else z_at.min()
    zr, z_at = z - z0, z_at - z0
    ps_val = None
    try:
        import csv
        for r in csv.DictReader(open(PS)):
            if r["name"] == name:
                ps_val = (float(r["d_mu_z_D"]),)
    except Exception:  # noqa: BLE001
        pass
    if ps_val:
        print(f"per_structure.csv: {ps_val[0]:+.3f} D")
        assert abs(out["new"][1][-1] - ps_val[0]) < 5e-3, "dipole mismatch"

    FIG.mkdir(exist_ok=True)
    import csv as _c
    with open(FIG / f"dipole_profile_{name}.csv", "w", newline="") as fh:
        w = _c.writer(fh); w.writerow(["z_rel_A", "rho_gt_planar", "dq_new", "mu_new_D"])
        for i in range(nz):
            w.writerow([f"{zr[i]:.5f}", f"{pg[i]:.6e}", f"{out['new'][0][i]:.6e}", f"{out['new'][1][i]:.5f}"])

    xmin, xmax = float(z_at.min() - 5.0), float(z_at.max() + 6.0)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True, gridspec_kw=dict(height_ratios=[1.1, 1], hspace=0.08))
    cn = P["red"]
    for ax in (a1, a2):
        ax.axhline(0, color="k", lw=0.5)
        ax.axvline(0, color="k", lw=0.8, ls="--", zorder=1)
    a1.plot(zr, out["new"][0], color=cn, lw=2.0)
    a1.fill_between(zr, out["new"][0], 0, color=cn, alpha=0.12)
    a1.set_ylabel(r"$\Delta q(z)$ ($e$ per plane)")
    a2.plot(zr, out["new"][1], color=cn, lw=2.0)
    a2.set_ylabel(r"cumulative $\Delta\mu_z$ (D)")
    a2.set_xlabel(r"Height above lowest Cu atom ($\mathrm{\AA}$)")
    a2.set_xlim(xmin, xmax)
    ymin = a1.get_ylim()[0]
    for el in [e for e in ("Cu", "O", "C", "H") if (sym == e).any()]:
        m = sym == el
        a1.scatter(z_at[m], np.full(int(m.sum()), ymin), s=70, facecolor=jmol_colors[atomic_numbers[el]],
                   edgecolors="k", linewidths=0.5, clip_on=False, zorder=5, label=el)
    lo, hi = a1.get_ylim()
    a1.set_ylim(lo, hi + 0.2 * (hi - lo))   # head-room so the legend does not cover the curves
    a1.legend(loc="upper left", fontsize=plot_style.FONTSIZE["legend"] - 2, framealpha=0.95, ncol=2)  # atoms only
    written = savefig(fig, FIG / f"dipole_profile_{name}.png", dpi=300)
    print("saved", *written)


if __name__ == "__main__":
    main()
