#!/usr/bin/env python3
"""Aggregate 45_descriptor_robustness.py: floor sensitivity of the exchange term (Spearman of E2_HX vs property errors) and the dipole bound check.
Writes results/descriptors/robustness_summary.csv and prints the numbers quoted in the SI."""
import glob, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
REV = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("m", REV / "60_manuscript_figs.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
df = m.load_all()
r = pd.concat([pd.read_csv(f) for f in glob.glob(str(REV / "results/descriptors/robust_part_*.csv"))]); print(len(r), "structures")
de = pd.read_csv(REV / "results/descriptors/descriptors_per_structure.csv")[["name", "E2_HX_per_atom_meV"]]
d = df.merge(r, on="name").merge(de, on="name")
rows = []
for y in ("abs_dE", "force_mae_meV_A", "wf_err"):
    for tag in ("5", "4", "3"):
        x = f"E2_HX_per_atom_meV_floor{tag}"; s = d[[x, y]].dropna(); s = s[(s[y] > 0) & (s[x] > 0)]
        rows.append(dict(property=y, floor=f"1e-{tag}", rho=spearmanr(s[x], s[y])[0], n=len(s)))
fl = pd.DataFrame(rows); print(fl.round(3).to_string())
r4 = (d.E2_HX_per_atom_meV_floor4 - d.E2_HX_per_atom_meV).abs().max(); print("max |floor4 - stored E2|", r4)
for tag in ("5", "3"):
    print("median relative change of E2 floor", tag, "vs 1e-4:", float(((d[f"E2_HX_per_atom_meV_floor{tag}"] / d.E2_HX_per_atom_meV_floor4) - 1).abs().median()),
          "max", float(((d[f"E2_HX_per_atom_meV_floor{tag}"] / d.E2_HX_per_atom_meV_floor4) - 1).abs().max()))
sl = d.dropna(subset=["bound"]); sl = sl[sl.dp2.notna()]
ok = sl.dp2 <= sl.bound * (1 + 1e-9); print("slabs", len(sl), "bound satisfied", int(ok.sum()), "median dp2/bound", float((sl.dp2 / sl.bound).median()), "max", float((sl.dp2 / sl.bound).max()))
print("ratio E1D_per/E1D_open median", float((sl.E1D_per_meV / sl.E1D_open_meV).median()))
print("share of E_H(3D) in planar periodic part, median", float((sl.E1D_per_meV / (sl.E_H_meV_atom * sl.n_atoms)).median()) if "n_atoms" in sl else "n/a")
fl.to_csv(REV / "results/descriptors/robustness_summary.csv", index=False)
