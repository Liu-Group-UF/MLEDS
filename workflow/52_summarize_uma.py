#!/usr/bin/env python3
"""Summarize UMA vs ML-density (non-SCF) energy/force errors by category.

Energy errors are reported raw (|E_UMA - (E_DFT - Edisp)|/atom) and after fitting one
chemical potential per element over the whole set, which removes the constant offsets
between the UMA heads (RPBE for oc20) and our PBE reference.
Writes results/uma/uma_summary_by_category.csv
"""
import sys

import numpy as np
import pandas as pd

from common import REPO, REV

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "py-scripts"))
from mleds_utils import structure_type  # noqa: E402

d = pd.read_csv(REV / "results" / "uma" / "uma_per_structure.csv")
d["category"] = d.name.map(structure_type)
els = ["n_Cu", "n_O", "n_C", "n_H"]
for t in ("oc20", "omat"):
    y = (d[f"E_uma_{t}"] - d.E_dft_noD3).values
    X = d[els].values
    mu, *_ = np.linalg.lstsq(X, y, rcond=None)
    d[f"dE_raw_{t}"] = y / d.n_atoms
    d[f"dE_ref_{t}"] = (y - X @ mu) / d.n_atoms
    print(f"{t}: fitted per-element offsets (eV) {dict(zip(els, mu.round(3)))}")
med = lambda s: s.abs().median() * 1e3
g = d.groupby("category").agg(
    n=("name", "size"),
    ML_nscf_dE=("nscf_dE_per_atom", med),
    oc20_dE_raw=("dE_raw_oc20", med),
    oc20_dE_ref=("dE_ref_oc20", med),
    omat_dE_ref=("dE_ref_omat", med),
    ML_nscf_F=("nscf_force_mae", lambda s: s.median() * 1e3),
    oc20_F=("uma_oc20_force_mae", lambda s: s.median() * 1e3),
    omat_F=("uma_omat_force_mae", lambda s: s.median() * 1e3),
).round(1)
print("median |dE| (meV/atom), median force MAE (meV/A)")
print(g.to_string())
print(f"median |Edisp|/atom = {(d.Edisp / d.n_atoms).abs().median() * 1e3:.0f} meV")
g.to_csv(REV / "results" / "uma" / "uma_summary_by_category.csv")
d.to_csv(REV / "results" / "uma" / "uma_per_structure_annotated.csv", index=False)
