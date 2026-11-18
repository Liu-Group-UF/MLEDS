#!/usr/bin/env python3
"""Centre a slab in its cell along the surface normal before the ground-truth DFT calculation.

The VASP dipole correction is set with DIPOL = 0.5 0.5 0.5, i.e. it assumes the charge of the slab is centred in the cell.
This script translates the slab along the third lattice vector so that its ionic-charge centre (POTCAR ZVAL weights,
unwrapped about the middle of the vacuum gap) sits at fractional z = 0.5. Atom order and in-plane coordinates are unchanged.
Bulk structures (no vacuum) must not be passed through this script.

Usage:  python 01_prepare_slab.py POSCAR_IN POSCAR_OUT [--zval Cu=11 O=6 C=4 H=1]
        python 01_prepare_slab.py --check POSCAR_IN          # report the offset only
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from ase.io import read, write

DEFAULT_ZVAL = {"Cu": 11.0, "O": 6.0, "C": 4.0, "H": 1.0}   # valence of the PAW potentials used in this work


def ionic_centre(frac_z: np.ndarray, zval: np.ndarray) -> float:
    """Ionic-charge centre (fractional z) with the periodic cut placed in the middle of the largest gap."""
    zs = np.sort(frac_z % 1.0)
    gaps = np.diff(np.r_[zs, zs[0] + 1])
    i = int(np.argmax(gaps))
    cut = (zs[i] + gaps[i] / 2) % 1.0
    u = (frac_z - cut) % 1.0
    return float(((u * zval).sum() / zval.sum() + cut) % 1.0)


def centre_offset(atoms, zval_map: dict[str, float]) -> float:
    zval = np.array([zval_map[s] for s in atoms.get_chemical_symbols()])
    return ionic_centre(atoms.get_scaled_positions(wrap=False)[:, 2], zval) - 0.5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("poscar_in", type=Path)
    ap.add_argument("poscar_out", type=Path, nargs="?")
    ap.add_argument("--zval", nargs="*", default=[], help="override valences, e.g. Cu=11 O=6")
    ap.add_argument("--check", action="store_true", help="only print the offset of the ionic-charge centre from 0.5")
    a = ap.parse_args()
    zmap = dict(DEFAULT_ZVAL)
    zmap.update({k: float(v) for k, v in (s.split("=") for s in a.zval)})
    atoms = read(a.poscar_in)
    cell = np.array(atoms.cell)
    if abs(cell[2][0]) > 1e-6 or abs(cell[2][1]) > 1e-6:
        raise SystemExit("third lattice vector must be along z")
    off = centre_offset(atoms, zmap)
    print(f"ionic-charge centre offset from 0.5: {off:+.4f} (fractional z)")
    if a.check or a.poscar_out is None:
        return
    sp = atoms.get_scaled_positions(wrap=False)
    sp[:, 2] = (sp[:, 2] - off) % 1.0
    atoms.set_scaled_positions(sp)
    print(f"after centring: {centre_offset(atoms, zmap):+.2e}")
    write(a.poscar_out, atoms, format="vasp", direct=True, sort=False, vasp5=True)


if __name__ == "__main__":
    main()
