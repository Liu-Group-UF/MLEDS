#!/usr/bin/env python3
"""NMAE (normalised, as in 15_evaluate_density.py) and surface-normal dipole error of the ML and oracle-D densities for the 60-slab subset."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from common import REPO, REV, oracle_densities, read_chgcar_density, unwrapped_z

CUBES = REPO / "evaluation_results/fullgrid_s43/cubes"


def dipole(cell, gt, rho):
    nz = gt.shape[2]; c = cell[2, 2]; area = abs(np.cross(cell[0], cell[1])[2]); dz = c / nz
    z, shift = unwrapped_z(gt.mean(axis=(0, 1)), c)
    pg, pm = np.roll(gt.mean(axis=(0, 1)), shift), np.roll(rho.mean(axis=(0, 1)), shift)
    z_c = float((pg * z).sum() / pg.sum())
    return float(((pm - pg) * (z - z_c)).sum() * area * dz)


rows = []
for n in [l.strip() for l in open(REV / "oracle_names.txt") if l.strip()]:
    gtd = REPO / "dft_gt" / n
    if not gtd.is_dir():
        gtd = REPO / "dft_gt" / n
    cell, gt = read_chgcar_density(gtd / "CHGCAR")
    ml = np.asarray(np.load(CUBES / f"{n}.npy"), dtype=np.float64)
    if ml.ndim == 4:
        ml = ml[..., 0]
    ml *= gt.sum() / ml.sum()
    o = oracle_densities(cell, gt, ml)
    den = np.abs(gt).sum()
    nm = lambda r: 100 * np.abs(r * (gt.sum() / r.sum()) - gt).sum() / den   # noqa: E731
    rows.append(dict(name=n, nmae_ml=nm(ml), nmae_D=nm(o["D"]), nmae_P=nm(o["P"]), dmu_ml=dipole(cell, gt, ml), dmu_D=dipole(cell, gt, o["D"]),
                     dN_D=float((o["D"].sum() - gt.sum()) / gt.sum())))
    print(n, f"{rows[-1]['nmae_ml']:.4f} -> {rows[-1]['nmae_D']:.4f}  dmu {rows[-1]['dmu_ml']:+.3f} -> {rows[-1]['dmu_D']:+.2e}", flush=True)
out = REV / "results/oracleD_s43"; out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out / "nmae_dipole.csv", index=False)
