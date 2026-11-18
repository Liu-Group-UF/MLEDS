#!/usr/bin/env python3
"""Full-grid evaluation of ML densities on the 511 test structures against the ground-truth densities of data/mleds.

For each test structure:
  N_GT, N_ML_raw (electrons), dN
  NMAE before normalisation (raw prediction) and after rescaling to N_GT   [NMAE = 100 sum|rho_ML-rho_GT| / sum rho_GT]
  surface-normal dipole error d_mu_z (Debye) of the NORMALISED density (slabs only): planar-averaged density, periodic cut in
  the middle of the vacuum, moment about the GT electronic centre
Usage: python 15_evaluate_density.py --cubes <dir with NAME.npy> --tag s43 --task 0 --ntasks 10     (16_run_evaluate_density.sh)
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np

from common import DEBYE_PER_EA, REPO, REV, unwrapped_z, GT_DIR

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "py-scripts"))
from mleds_utils import structure_type  # noqa: E402

V3 = REPO / "data/mleds"
OUT = REV / "results/eval"


def test_names() -> list[str]:
    fl = [l.strip() for l in (V3 / "filelist.txt").read_text().splitlines() if l.strip()]
    return [fl[i] for i in json.loads((V3 / "split_v2.json").read_text())["test"]]


def dipole_z(gt, ml, cell) -> tuple[float, float]:
    """(d_mu_z in e*A, vacuum gap in A); gt, ml on the same grid, ml already normalised."""
    normal = np.cross(cell[0], cell[1])
    area = float(np.linalg.norm(normal))
    normal = normal / area
    h = float(abs(cell[2] @ normal))
    nz = gt.shape[2]
    dz = h / nz
    pg, pm = gt.mean(axis=(0, 1)), ml.mean(axis=(0, 1))
    z, shift = unwrapped_z(pg, h)
    pg, pm = np.roll(pg, shift), np.roll(pm, shift)
    low = pg < 1e-4 * pg.max()
    gap = 0.0
    if low.any():
        gap = (np.argmax(~low) + np.argmax(~low[::-1])) * dz
    z_c = float((pg * z).sum() / pg.sum())
    return float(((pm - pg) * (z - z_c)).sum() * area * dz), float(gap)


def metrics(gt, ml, vol, with_dipole, cell) -> dict:
    dV = vol / gt.size
    n_gt, n_ml = gt.sum() * dV, ml.sum() * dV
    den = np.abs(gt).sum()
    norm = ml * (n_gt / n_ml)
    r = dict(N_ML_raw=n_ml, dN=n_ml - n_gt, dN_rel=(n_ml - n_gt) / n_gt,
             nmae_raw_pct=100 * np.abs(ml - gt).sum() / den, nmae_norm_pct=100 * np.abs(norm - gt).sum() / den)
    if with_dipole:
        d, gap = dipole_z(gt, norm, cell)
        r.update(d_mu_z_D=d * DEBYE_PER_EA, vac_gap_A=gap)
    return r


def analyse(name: str, cubes: Path) -> dict:
    cat = structure_type(name)
    gt = np.load(V3 / f"{name}.npy", mmap_mode="r")
    gt = np.asarray(gt[..., 0] if gt.ndim == 4 else gt, dtype=np.float64)
    with open(V3 / f"{name}_atoms.pkl", "rb") as fh:
        at = pickle.load(fh)
    cell = np.array(at.cell)
    vol = abs(np.linalg.det(cell))
    slab = cat != "CuO/Cu Bulk"
    ml = np.asarray(np.load(cubes / f"{name}.npy"), dtype=np.float64)
    ml = ml[..., 0] if ml.ndim == 4 else ml
    if ml.shape != gt.shape:
        raise ValueError(f"grid mismatch {ml.shape} vs {gt.shape}")
    row = dict(name=name, category=cat, n_atoms=len(at), N_GT=gt.sum() * vol / gt.size,
               **metrics(gt, ml, vol, slab, cell))
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cubes", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--ntasks", type=int, default=1)
    ap.add_argument("--names", nargs="*")
    a = ap.parse_args()
    names = a.names or test_names()[a.task::a.ntasks]
    (OUT / a.tag).mkdir(parents=True, exist_ok=True)
    rows = []
    for n in names:
        try:
            r = analyse(n, a.cubes)
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL {n}: {exc}", flush=True)
            continue
        rows.append(r)
        print(f"{n:30s} {r['category']:18s} nmae raw/norm {r['nmae_raw_pct']:.4f}/{r['nmae_norm_pct']:.4f}"
              + (f" dmu_z {r['d_mu_z_D']:+.3f} D" if "d_mu_z_D" in r else ""), flush=True)
    out = OUT / a.tag / (f"part_{a.task}.csv" if not a.names else "adhoc.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)}/{len(names)})")


if __name__ == "__main__":
    main()
