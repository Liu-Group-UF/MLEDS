#!/usr/bin/env python3
"""Density-error descriptors of the seed-43 model (full-grid cubes vs data/mleds GT), all 511 test
structures, for correlation with the surface-normal dipole error and the Bader-charge errors.
Structure level (ML renormalised to the GT electron count, as for dipoles/Bader):
  nmae_norm_pct, nmae_raw_pct, dN_rel (raw), L2_per_atom, E_H_per_atom_meV, E2_HX_per_atom_meV (10_density_descriptors definitions),
  s_pred_all / s_pred_out (reduced gradient, whole cell / augmentation spheres masked),
  planar_abs_err = int |drho_bar(z)| dz * A  (e; planar-averaged density error),  planar_L1 / thickness descriptors:
  vac_gap_A, slab_thick_A, n_atoms
Atom level (sphere r_c = 2.0 A around each nucleus): local L1 = int|drho|, local signed = int drho, rho_GT in sphere, nn_count (<3 A)
Usage: python 41_descriptors.py --task T --ntasks N   -> results/descriptors/part_T.csv, atoms_part_T.csv
"""
from __future__ import annotations
import argparse, csv, importlib.util, json, pickle, sys
from pathlib import Path
import numpy as np
REV = Path(__file__).resolve().parent
sys.path.insert(0, str(REV))
spec = importlib.util.spec_from_file_location("d10", REV / "40_density_descriptors.py"); d10 = importlib.util.module_from_spec(spec); spec.loader.exec_module(d10)
from common import REPO, unwrapped_z, GT_DIR  # noqa: E402
from mleds_utils import structure_type  # noqa: E402
V3 = REPO / "data/mleds"
CUBES = REPO / "evaluation_results/fullgrid_s43/cubes"
OUT = REV / "results/descriptors"
RC = 2.0


def rcore_for(name):
    rc, el = {}, None
    for line in (GT_DIR / name / "POTCAR").read_text(errors="ignore").splitlines():
        if "TITEL" in line: el = line.split()[3].split("_")[0]
        elif "RCORE" in line and el is not None and el not in rc: rc[el] = float(line.split()[2]) * d10.BOHR
    return rc


def atom_local(drho, gt, cell, frac, dV):
    """per-atom sphere integrals (minimum image) via a bounding box of grid points."""
    nvec = np.array(drho.shape); bnorm = np.linalg.norm(np.linalg.inv(cell).T, axis=1); out = []
    for f in frac % 1.0:
        half = np.minimum(np.ceil(RC * bnorm * nvec).astype(int) + 1, nvec // 2); c = np.round(f * nvec).astype(int)
        idx = [np.arange(c[a] - half[a], c[a] + half[a] + 1) for a in range(3)]
        fi = [i / nvec[a] for a, i in enumerate(idx)]
        df = np.stack(np.meshgrid(*fi, indexing="ij"), -1) - f; df -= np.round(df)
        m = np.linalg.norm(df @ cell, axis=-1) < RC
        ii = np.ix_(*(i % nvec[a] for a, i in enumerate(idx)))
        d, g = drho[ii][m], gt[ii][m]
        out.append((float(np.abs(d).sum() * dV), float(d.sum() * dV), float(g.sum() * dV)))
    return out


def analyse(name):
    cat = structure_type(name)
    gt = np.load(V3 / f"{name}.npy", mmap_mode="r"); gt = np.asarray(gt[..., 0] if gt.ndim == 4 else gt, dtype=np.float64)
    at = pickle.load(open(V3 / f"{name}_atoms.pkl", "rb")); cell = np.array(at.cell); vol = abs(np.linalg.det(cell)); dV = vol / gt.size
    raw = np.asarray(np.load(CUBES / f"{name}.npy"), dtype=np.float64); raw = raw[..., 0] if raw.ndim == 4 else raw
    ml = raw * (gt.sum() / raw.sum()); drho = ml - gt; n = len(at)
    frac = at.get_scaled_positions(wrap=False); elems = at.get_chemical_symbols()
    inside = d10.sphere_mask(gt.shape, cell, elems, frac, True, rcore_for(name)); out = ~inside
    s_gt = d10.grad_mag(gt, cell) / (d10.C_TF * np.clip(gt, 1e-6, None) ** (4 / 3)); s_ml = d10.grad_mag(ml, cell) / (d10.C_TF * np.clip(ml, 1e-6, None) ** (4 / 3))
    w = np.clip(ml, 0, None); wavg = lambda s, m: float((w[m] * s[m]).sum() / w[m].sum())  # noqa: E731
    e_h = d10.hartree_energy(drho, cell); e_x2 = d10.exchange_second_order(drho, gt, dV)
    normal = np.cross(cell[0], cell[1]); area = float(np.linalg.norm(normal)); normal /= area; h = float(abs(cell[2] @ normal)); dz = h / gt.shape[2]
    pg, pd_ = gt.mean(axis=(0, 1)), drho.mean(axis=(0, 1))
    low = pg < 1e-4 * pg.max(); gap = float((np.argmax(~low) + np.argmax(~low[::-1])) * dz) if low.any() else 0.0
    row = dict(name=name, category=cat, n_atoms=n, vac_gap_A=gap, slab_thick_A=h - gap,
               nmae_norm_pct=100 * np.abs(drho).sum() / gt.sum(), nmae_raw_pct=100 * np.abs(raw - gt).sum() / gt.sum(),
               dN_rel=float((raw.sum() - gt.sum()) / gt.sum()),
               L2_per_atom=float(np.sqrt((drho ** 2).sum() * dV / n)), E_H_per_atom_meV=1e3 * e_h / n, E2_HX_per_atom_meV=1e3 * (e_h + e_x2) / n,
               s_pred_all=wavg(s_ml, np.ones_like(out)), s_pred_out=wavg(s_ml, out),
               planar_abs_err=float(np.abs(pd_).sum() * dz * area), planar_L2=float(np.sqrt((pd_ ** 2).sum() * dz * area)))
    loc = atom_local(drho, gt, cell, frac, dV)
    pos = at.get_positions(); inv = np.linalg.inv(cell); arows = []
    for i, (l1, sg, rg) in enumerate(loc):
        df = (pos - pos[i]) @ inv; df -= np.round(df); dist = np.linalg.norm(df @ cell, axis=1)
        arows.append(dict(name=name, category=cat, atom=i, element=elems[i], local_L1=l1, local_signed=sg, rho_sphere=rg, nn_count=int(((dist < 3.0) & (dist > 0)).sum())))
    return row, arows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task", type=int, default=0); ap.add_argument("--ntasks", type=int, default=1); ap.add_argument("--names", nargs="*")
    a = ap.parse_args()
    names = a.names or [l.strip() for l in (REV / "test_names.txt").read_text().splitlines() if l.strip()][a.task::a.ntasks]
    OUT.mkdir(parents=True, exist_ok=True); rows, arows = [], []
    for nme in names:
        try: r, ar = analyse(nme)
        except Exception as exc: print(f"FAIL {nme}: {exc}", flush=True); continue
        rows.append(r); arows += ar
        print(f"{nme:30s} L2/at {r['L2_per_atom']:.4f} EH/at {r['E_H_per_atom_meV']:.3f} s_out {r['s_pred_out']:.3f} planar_abs {r['planar_abs_err']:.3f}", flush=True)
    tag = f"part_{a.task}" if not a.names else "adhoc"
    for fn, R in ((f"{tag}.csv", rows), (f"atoms_{tag}.csv", arows)):
        with open(OUT / fn, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(R[0])); w.writeheader(); w.writerows(R)
    print(f"wrote {len(rows)}/{len(names)}")


if __name__ == "__main__": main()
