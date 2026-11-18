#!/usr/bin/env python3
"""Oracle-corrected CHGCAR for the seed-43 model (s43) in the CENTRED frame of the relabelled GT run.
 D: rho_ML*(1 + a (z-<z>)), one scalar a chosen so the surface-normal dipole error vanishes (charge conserved by construction)
 P: planar profile of the ML density replaced by the GT one
Same non-SCF protocol as 24_run_wf_lvhar.sh (GT PAW occupancies, --aug); ML density rescaled to the GT electron count first.
Usage: python 27_build_oracle.py --name NAME --ml-npy CUBES/NAME.npy --gt-chgcar GT/CHGCAR --out CHGCAR --variant D|P"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from ase.calculators.vasp import VaspChargeDensity
from pymatgen.io.vasp import Chgcar

from common import oracle_densities, read_chgcar_density


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ml-npy", type=Path, required=True)
    ap.add_argument("--gt-chgcar", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--variant", choices=["D", "P"], default="D")
    a = ap.parse_args()
    cell, gt = read_chgcar_density(a.gt_chgcar)
    ml = np.asarray(np.load(a.ml_npy), dtype=np.float64)
    if ml.ndim == 4:
        ml = ml[..., 0]
    if ml.shape != gt.shape:
        raise SystemExit(f"grid mismatch ML {ml.shape} vs GT {gt.shape}")
    ml *= gt.sum() / ml.sum()
    o = oracle_densities(cell, gt, ml)
    rho = o[a.variant]
    atoms = VaspChargeDensity(str(a.gt_chgcar)).atoms[0]
    aug = Chgcar.from_file(str(a.gt_chgcar)).data_aug
    if not (aug and "total" in aug):
        raise SystemExit("no augmentation occupancies in GT CHGCAR")
    vcd = VaspChargeDensity(filename=None)
    vcd.atoms.append(atoms)
    vcd.chg.append(rho)
    vcd.chgdiff.append(np.zeros_like(rho))
    vcd.aug = "".join(aug["total"])
    vcd.write(str(a.out), format="chgcar")
    dV = o["dV"]
    nm = lambda x: 100 * np.abs(x - gt).sum() / gt.sum()
    print(f"{a.name} oracle{a.variant}: Ne_GT={gt.sum()*dV:.4f} Ne_new={rho.sum()*dV:.4f} min={rho.min():.2e} "
          f"NMAE ML={nm(ml):.4f}% oracle={nm(rho):.4f}%  dmu_z removed={o['dmu_z']:+.4f} e*A")


if __name__ == "__main__":
    main()
