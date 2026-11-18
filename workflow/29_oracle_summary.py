#!/usr/bin/env python3
"""Per-category summary of the oracle-D test (60 slabs): per-end WF error, NMAE and dipole error before/after; prints LaTeX rows for SI sec:oracle."""
import importlib.util
import numpy as np
import pandas as pd
from pathlib import Path
REV = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("m", REV / "60_manuscript_figs.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
od = pd.read_csv(REV / "results/oracleD_s43/per_slab.csv"); nm = pd.read_csv(REV / "results/oracleD_s43/nmae_dipole.csv")
d = od.merge(nm, on="name")
def ends(g, col): return pd.concat([g[f"{col}_up"].abs(), g[f"{col}_lo"].abs()]).dropna().to_numpy() * 1000
rows = []
for c in m.ORDER + ["ALL"]:
    g = d if c == "ALL" else d[d.category == c]
    if len(g) == 0: continue
    a, b = ends(g, "err_ml"), ends(g, "err_or")
    rows.append(dict(category=("All slabs" if c == "ALL" else m.NAME[c]), n=len(g), wf_ml=np.median(a), wf_or=np.median(b), wf_ml_mean=a.mean(), wf_or_mean=b.mean(),
                     improved=int((b < a).sum()), ends=len(a), nmae_ml=g.nmae_ml.median(), nmae_D=g.nmae_D.median(), dmu_ml=g.dmu_ml.abs().median(), dmu_D=g.dmu_D.abs().median(),
                     dN=g.dN_D.abs().max()))
r = pd.DataFrame(rows); print(r.round(4).to_string())
r.to_csv(REV / "results/oracleD_s43/summary_by_category.csv", index=False)
for _, x in r.iterrows():
    print(f"{x.category} & {x.n} & {x.wf_ml:.0f} & {x.wf_or:.0f} & {x.nmae_ml:.3f} & {x.nmae_D:.3f} & {x.dmu_ml:.2f} & {x.dmu_D:.1g} \\\\")
print("NMAE ML mean %.4f -> D mean %.4f ; max |dN|/N %.2e" % (d.nmae_ml.mean(), d.nmae_D.mean(), d.dN_D.abs().max()))
