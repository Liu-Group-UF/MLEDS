#!/usr/bin/env python3
"""Robustness checks of the second-order descriptor for all 511 test structures (same inputs as 41_descriptors.py).
  * exchange term with the density floor of f_x at 1e-5 / 1e-4 / 1e-3 e/A^3  -> E2_HX_per_atom_meV_floor{5,4,3}
  * planar (G_par = 0) part of the Hartree energy of a slab, open-boundary and periodic (zero-mean-field) forms, signed dipole error dp_z (e A),
    and the periodic Cauchy-Schwarz bound dp_z^2 <= A*l/(2*pi*(1-l/Lz)) * E_per  (l = length over which |Q(z)| > 1e-4 max|Q|):
        E_open = 2 pi/A int Q^2 dz,   E_per = 2 pi/A [int Q^2 dz - (int Q dz)^2 / Lz],   Q(z) = A int_0^z drho_bar dz'
Usage: python 45_descriptor_robustness.py --task T --ntasks N -> results/descriptors/robust_part_T.csv"""
import argparse, csv, importlib.util, pickle, sys
from pathlib import Path
import numpy as np
REV = Path(__file__).resolve().parent; sys.path.insert(0, str(REV))
spec = importlib.util.spec_from_file_location("d10", REV / "40_density_descriptors.py"); d10 = importlib.util.module_from_spec(spec); spec.loader.exec_module(d10)
from common import REPO  # noqa: E402
V3 = REPO / "data/mleds"; CUBES = REPO / "evaluation_results/fullgrid_s43/cubes"; OUT = REV / "results/descriptors"
K_E = 14.399645  # eV A


def ex2(drho, rho, dV, floor):
    cx = 0.75 * (3 / np.pi) ** (1 / 3)
    r = np.clip(rho, floor, None) * d10.BOHR ** 3; d = drho * d10.BOHR ** 3
    return float(0.5 * (-(4 / 9) * cx * r ** (-2 / 3) * d ** 2).sum() * dV / d10.BOHR ** 3 * d10.HARTREE)


def analyse(name):
    gt = np.load(V3 / f"{name}.npy", mmap_mode="r"); gt = np.asarray(gt[..., 0] if gt.ndim == 4 else gt, dtype=np.float64)
    at = pickle.load(open(V3 / f"{name}_atoms.pkl", "rb")); cell = np.array(at.cell); dV = abs(np.linalg.det(cell)) / gt.size; n = len(at)
    raw = np.asarray(np.load(CUBES / f"{name}.npy"), dtype=np.float64); raw = raw[..., 0] if raw.ndim == 4 else raw
    drho = raw * (gt.sum() / raw.sum()) - gt
    eh = d10.hartree_energy(drho, cell)
    row = dict(name=name, E_H_meV_atom=1e3 * eh / n)
    for tag, fl in (("5", 1e-5), ("4", 1e-4), ("3", 1e-3)):
        row[f"E2_HX_per_atom_meV_floor{tag}"] = 1e3 * (eh + ex2(drho, gt, dV, fl)) / n
    # planar part; the cells are slab cells with a3 along z
    A = float(np.linalg.norm(np.cross(cell[0], cell[1]))); Lz = float(abs(cell[2, 2])); dz = Lz / gt.shape[2]
    p = drho.mean(axis=(0, 1)); Q = A * np.cumsum(p) * dz; Q = Q - Q[0] * 0
    # remove the tiny net-charge residual so that Q(Lz)=0 (the normalised prediction is neutral up to rounding)
    Q = Q - np.linspace(0, Q[-1], Q.size)
    sup = np.abs(Q) > 1e-4 * np.abs(Q).max(); ell = float(sup.sum() * dz) if sup.any() else 0.0
    I1, I2 = float(Q.sum() * dz), float((Q ** 2).sum() * dz)
    e_open = 2 * np.pi / A * I2 * K_E; e_per = 2 * np.pi / A * (I2 - I1 ** 2 / Lz) * K_E
    dp = -I1                                    # electronic density moment, e A
    bound = A * ell / (2 * np.pi * (1 - ell / Lz)) * e_per / K_E if ell < Lz else np.nan
    row.update(A=A, Lz=Lz, ell=ell, dp_z=dp, E1D_open_meV=1e3 * e_open, E1D_per_meV=1e3 * e_per, dp2=dp ** 2, bound=bound)
    return row


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task", type=int, default=0); ap.add_argument("--ntasks", type=int, default=1); ap.add_argument("--names", nargs="*")
    a = ap.parse_args()
    names = a.names or [l.strip() for l in (REV / "test_names.txt").read_text().splitlines() if l.strip()][a.task::a.ntasks]
    rows = []
    for nme in names:
        try: rows.append(analyse(nme)); print(nme, flush=True)
        except Exception as exc: print(f"FAIL {nme}: {exc}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True); tag = f"robust_part_{a.task}" if not a.names else "robust_adhoc"
    with open(OUT / f"{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__": main()
