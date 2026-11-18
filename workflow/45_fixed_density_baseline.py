#!/usr/bin/env python3
"""Fixed-density baselines for the 482 slabs (SI Robustness checks): how far the non-SCF energy and force of the *exact* DFT density
(E_NS[rho0], F_NS[rho0], recomputed in the work-function runs) are from the SCF values, and how much the energy/force errors of the
predicted density change if the work-function (LVHAR) runs are used as reference.
Reads runs/wf_lvhar_s43/NAME/{gt,ml}/RESULT.txt|OUTCAR, results/nscf/per_structure.csv, dft_gt SCF OUTCARs.
Writes results/fixed_density_baseline_slabs.csv and results/fixed_density_force_baseline_slabs.csv  (--outdir to change)."""
import argparse, re
from pathlib import Path
import numpy as np, pandas as pd

REV = Path(__file__).resolve().parent; REPO = REV.parent
ap = argparse.ArgumentParser(); ap.add_argument("--outdir", default=str(REV / "results")); a = ap.parse_args(); out = Path(a.outdir)
ns = pd.read_csv(REV / "results/nscf/per_structure.csv").set_index("name")
names = [l.strip() for l in open(REV / "wf_slab_names.txt") if l.strip()]


def toten(p):
    t = p.read_text() if p.exists() else ""; r = re.search(r"TOTEN\s*=\s*(-?[\d.]+)", t); return float(r.group(1)) if r else np.nan


rows = []
for n in names:
    eg, em = toten(REV / f"runs/wf_lvhar_s43/{n}/gt/RESULT.txt"), toten(REV / f"runs/wf_lvhar_s43/{n}/ml/RESULT.txt")
    if n in ns.index:
        nat = ns.loc[n, "n_atoms"]
        rows.append(dict(name=n, cat=ns.loc[n, "category"], nat=nat, ns_gt_minus_scf=(eg - ns.loc[n, "E_gt"]) / nat * 1e3, ml_lv_minus_ml=(em - ns.loc[n, "E_ml"]) / nat * 1e3,
                         dE=ns.loc[n, "dE_per_atom_meV"], dE_lv=(em - eg) / nat * 1e3))
d = pd.DataFrame(rows); d.to_csv(out / "fixed_density_baseline_slabs.csv", index=False)
print(len(d), "slabs; median |E_NS[rho0]-E_SCF| per atom (meV):", d.ns_gt_minus_scf.abs().median())


def forces(p, n):
    b = Path(p).read_bytes(); i = b.rfind(b"TOTAL-FORCE"); L = b[i:].decode(errors="ignore").splitlines()
    return np.array([[float(x) for x in l.split()[3:6]] for l in L[2:2 + n]])


rows = []
for n in names:
    nat = int(ns.loc[n, "n_atoms"]); g = REV / f"runs/wf_lvhar_s43/{n}/gt/OUTCAR"
    s = REPO / f"dft_gt/{n}/OUTCAR"
    pass
    try: fb = np.abs(forces(g, nat) - forces(s, nat)).mean() * 1e3
    except Exception: fb = np.nan
    rows.append(dict(name=n, cat=ns.loc[n, "category"], fbase=fb, fml=ns.loc[n, "force_mae_meV_A"]))
pd.DataFrame(rows).to_csv(out / "fixed_density_force_baseline_slabs.csv", index=False)
