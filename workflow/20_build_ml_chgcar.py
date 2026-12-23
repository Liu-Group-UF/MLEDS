#!/usr/bin/env python3
"""CHGCAR from the ML-predicted density, in the frame of the GT run (dft_gt/NAME).
  --aug : copy the PAW augmentation occupancies of the GT SCF CHGCAR, up to the l set by LMAXMIX in that run  (non-SCF protocol of the paper)
  no --aug : density only (SCF start: nothing from the ground truth except the electron count)
The ML pseudo-density is rescaled to the GT electron count (as in the paper's non-SCF input).
Usage: python 20_build_ml_chgcar.py --name NAME --ml-npy CUBES/NAME.npy --gt-chgcar dft_gt/NAME/CHGCAR --out CHGCAR [--aug]"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from ase.calculators.vasp import VaspChargeDensity
from pymatgen.io.vasp import Chgcar

from common import read_chgcar_density


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ml-npy", type=Path, required=True)
    ap.add_argument("--gt-chgcar", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--aug", action="store_true")
    a = ap.parse_args()
    cell, gt = read_chgcar_density(a.gt_chgcar)
    ml = np.asarray(np.load(a.ml_npy), dtype=np.float64)
    if ml.ndim == 4:
        ml = ml[..., 0]
    if ml.shape != gt.shape:
        raise SystemExit(f"grid mismatch ML {ml.shape} vs GT {gt.shape}")
    n_raw = ml.sum()
    ml *= gt.sum() / n_raw
    atoms = VaspChargeDensity(str(a.gt_chgcar)).atoms[0]
    vcd = VaspChargeDensity(filename=None)
    vcd.atoms.append(atoms)
    vcd.chg.append(ml)
    vcd.chgdiff.append(np.zeros_like(ml))
    if a.aug:
        aug = Chgcar.from_file(str(a.gt_chgcar)).data_aug
        if aug and "total" in aug:
            vcd.aug = "".join(aug["total"])
        else:
            raise SystemExit("no augmentation occupancies in GT CHGCAR")
    vcd.write(str(a.out), format="chgcar")
    dV = abs(np.linalg.det(cell)) / gt.size
    print(f"{a.name}: Ne_GT={gt.sum() * dV:.4f} Ne_ML_raw={n_raw * dV:.4f} NMAE={100 * np.abs(ml - gt).sum() / gt.sum():.4f}% aug={a.aug}")


if __name__ == "__main__":
    main()
