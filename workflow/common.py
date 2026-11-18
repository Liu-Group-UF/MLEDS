"""Shared paths and helpers for the MLEDS workflow.

Directory layout (all relative to the repository root, MLEDS_ROOT):
  data/mleds/            dataset: NAME.npy (density, e/A^3), NAME_atoms.pkl, filelist.txt, split_v2.json, probe_counts.csv
  dft_gt/NAME/           ground-truth DFT run of every structure (POSCAR, INCAR, KPOINTS, POTCAR, CHGCAR, OUTCAR, ...)
  evaluation_results/    model predictions (full-grid cubes, probe NMAE)
  workflow/runs, results, figures   outputs of the workflow scripts
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("MLEDS_ROOT", Path(__file__).resolve().parents[1])).resolve()
REV = REPO / "workflow"
DATA = REPO / "data" / "mleds"
GT_DIR = REPO / "dft_gt"

K_E = 14.399645  # e^2/(4 pi eps0) in eV*Angstrom
DEBYE_PER_EA = 4.803204

sys.path.insert(0, str(REV))
sys.path.insert(0, str(REPO / "py-scripts"))
from fast_chgcar import read_chgcar_density  # noqa: E402,F401


def check_slab_cell(cell: np.ndarray) -> None:
    """Analyses assume a3 || z and a1, a2 in the xy plane (true for this dataset)."""
    if abs(cell[0, 2]) > 1e-6 or abs(cell[1, 2]) > 1e-6 or np.linalg.norm(cell[2, :2]) > 1e-6:
        raise ValueError("cell is not a standard slab cell (a3 must be along z)")


def unwrapped_z(planar_gt: np.ndarray, c: float) -> tuple[np.ndarray, int]:
    """z coordinate per grid plane with the periodic cut placed in the middle of the
    vacuum (centre of the longest run of near-zero planar density), so the slab is
    contiguous. Returns z (Angstrom, monotonic after the cut) and the roll shift."""
    nz = planar_gt.size
    low = planar_gt < 1e-4 * planar_gt.max()
    best_len, best_mid, i = 0, 0, 0
    doubled = np.concatenate([low, low])
    while i < nz:
        if doubled[i]:
            j = i
            while j < i + nz and doubled[j]:
                j += 1
            if j - i > best_len:
                best_len, best_mid = j - i, (i + j) // 2
            i = j
        else:
            i += 1
    cut = best_mid % nz
    shift = -cut  # np.roll(x, shift) puts the vacuum centre at index 0
    z = np.arange(nz) * c / nz
    return z, shift


def oracle_densities(cell: np.ndarray, gt: np.ndarray, ml: np.ndarray) -> dict:
    """GT-informed corrections of the ML density, returned on the ORIGINAL grid order.

    D: rho_ML * (1 + a (z - <z>)), a chosen so the z-dipole error vanishes (one scalar)
    P: rho_ML * rhobar_GT(z) / rhobar_ML(z), i.e. the planar profile is replaced
    Dipole removal by one scalar (D) or planar-profile replacement (P).
    """
    nz = gt.shape[2]
    c = cell[2, 2]
    area = abs(np.cross(cell[0], cell[1])[2])
    dz = c / nz
    dV = area * c / gt.size
    z, shift = unwrapped_z(gt.mean(axis=(0, 1)), c)
    pg = np.roll(gt.mean(axis=(0, 1)), shift)
    pm = np.roll(ml.mean(axis=(0, 1)), shift)
    z_c = float((pg * z).sum() / pg.sum())
    dmu_z = float(((pm - pg) * (z - z_c)).sum() * area * dz)
    s = z - z_c
    s_mean = float((pm * s).sum() / pm.sum())
    var = float((pm * (s - s_mean) ** 2).sum() * area * dz)
    fac_d = np.roll(1 - dmu_z / var * (s - s_mean), -shift)
    fac_p = np.roll(np.where(pm > 1e-12, pg / np.maximum(pm, 1e-12), 1.0), -shift)
    ml_d = ml * fac_d[None, None, :]
    ml_p = ml * fac_p[None, None, :]
    ml_p *= gt.sum() / ml_p.sum()
    return {"D": ml_d, "P": ml_p, "dmu_z": dmu_z, "dV": dV}


def parse_wf(outcar_or_result: Path) -> dict:
    """E-fermi and the two vacuum levels (upper, lower) from OUTCAR or RESULT.txt."""
    ef = vac_up = vac_lo = np.nan
    for line in outcar_or_result.read_text(errors="ignore").splitlines():
        if "E-fermi" in line:
            ef = float(line.split()[2])
        elif "vacuum level on the upper side and lower side" in line:
            nums = re.findall(r"[-+]?\d+\.\d+", line)
            vac_up, vac_lo = float(nums[-2]), float(nums[-1])
    return {"efermi": ef, "vac_upper": vac_up, "vac_lower": vac_lo,
            "wf_upper": vac_up - ef, "wf_lower": vac_lo - ef}
