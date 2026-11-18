#!/usr/bin/env python3
"""Bulk (CuO/Cu) non-SCF energy / force errors with full PAW on-site occupancies (LMAXMIX=4).
Reads runs/lmaxmix4_rerun/<name>/{scf,ml}: ML error = non-SCF on the ML density minus the SCF reference, both with LMAXMIX=4.
Writes results/bulk_lmx4_nscf.csv (dE_per_atom_meV, force_mae_meV_A, same definitions as 23_nscf_eval.py)."""
import re
from pathlib import Path
import numpy as np, pandas as pd

REV = Path(__file__).resolve().parent
RUN = REV / "runs/lmaxmix4_rerun"
ns = pd.read_csv(REV / "results/nscf/per_structure.csv")
bulk = ns[ns.category == "CuO/Cu Bulk"]


def forces(path, n):
    b = path.read_bytes(); i = b.rfind(b"TOTAL-FORCE")
    L = b[i:].decode(errors="ignore").splitlines()
    return np.array([[float(x) for x in l.split()[3:6]] for l in L[2:2 + n]])


rows = []
for _, r in bulk.iterrows():
    d = RUN / r["name"]
    if not (d / "RESULT.txt").exists():
        print("missing", r["name"]); continue
    res = {k: v.strip() for k, v in (l.split(None, 1) for l in (d / "RESULT.txt").read_text().splitlines() if l.strip())}
    n = int(r["n_atoms"])
    dE = (float(res["E_ml_lmaxmix4"]) - float(res["E_scf_lmaxmix4"])) / n * 1e3
    fm, fg = forces(d / "ml/OUTCAR", n), forces(d / "scf/OUTCAR", n)
    rows.append(dict(name=r["name"], category=r["category"], n_atoms=n, dE_per_atom_meV=dE,
                     force_mae_meV_A=float(np.abs(fm - fg).mean() * 1e3), force_max_meV_A=float(np.abs(fm - fg).max() * 1e3),
                     force_rmse_meV_A=float(np.sqrt(((fm - fg) ** 2).mean()) * 1e3),
                     E_ml=float(res["E_ml_lmaxmix4"]), E_gt=float(res["E_scf_lmaxmix4"]), dE_old_meV=r["dE_per_atom_meV"],
                     force_old_meV_A=r["force_mae_meV_A"], floor4_eV=float(res["floor4_eV"])))
out = pd.DataFrame(rows); out.to_csv(REV / "results/bulk_lmx4_nscf.csv", index=False)
print(len(out)); print(out[["dE_per_atom_meV", "force_mae_meV_A", "dE_old_meV", "force_old_meV_A"]].abs().median().round(3))
print(out.groupby(out.name.str.split("_").str[0])[["dE_per_atom_meV", "force_mae_meV_A", "dE_old_meV", "force_old_meV_A"]].apply(lambda g: g.abs().median()).round(3))

# patch results/nscf/per_structure.csv in place (original kept as per_structure_lmaxmix2.csv, written once)
P = REV / "results/nscf/per_structure.csv"; B = P.with_name("per_structure_lmaxmix2.csv")
if not B.exists():
    ns.to_csv(B, index=False)
full = pd.read_csv(B).set_index("name")
o = out.set_index("name")
for c in ("E_ml", "E_gt", "dE_per_atom_meV", "force_mae_meV_A", "force_max_meV_A", "force_rmse_meV_A"):
    full.loc[o.index, c] = o[c]
full.loc[o.index, "dE"] = (o.E_ml - o.E_gt)
full.reset_index().to_csv(P, index=False)
print("patched", P)
