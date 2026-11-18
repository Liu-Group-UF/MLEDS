#!/usr/bin/env python3
"""Aggregate runs/bader/*/bader.json (GT vs ML density, same frame) -> results/bader/{per_structure,per_atom}.csv
Two conventions: noref (valence density only) and refm (matched all-electron reference: AECCAR0 + that same valence density on both sides)."""
import csv, json, sys
from pathlib import Path
import numpy as np
REV = Path(__file__).resolve().parent
cat = {r["name"]: r["category"] for r in csv.DictReader(open(REV / "results/eval/s43/per_structure.csv"))}
out = REV / "results/bader"; out.mkdir(parents=True, exist_ok=True)
S, A = [], []
for n, c in cat.items():
    d = json.loads((REV / f"runs/bader/{n}/bader.json").read_text()); el = np.array(d["element"]); ads = np.isin(el, ["C", "H", "O", "N"])
    row = dict(name=n, category=c, n_atoms=len(el), n_ads=int(ads.sum()))
    for tag in ("noref", "refm"):
        e = np.array(d[f"ml_{tag}"]) - np.array(d[f"gt_{tag}"])
        row.update({f"mae_{tag}": np.abs(e).mean(), f"max_{tag}": np.abs(e).max(), f"mae_{tag}_cu": np.abs(e[~ads]).mean() if (~ads).any() else np.nan,
                    f"mae_{tag}_ads": np.abs(e[ads]).mean() if ads.any() else np.nan, f"net_ads_{tag}": e[ads].sum() if ads.any() else np.nan, f"sumerr_{tag}": e.sum()})
        for i, (x, ee) in enumerate(zip(el, e)):
            if tag == "refm": A.append(dict(name=n, category=c, atom=i, element=x, dq_refm=ee, dq_noref=np.array(d["ml_noref"])[i] - np.array(d["gt_noref"])[i]))
    S.append(row)
import pandas as pd
ps = pd.DataFrame(S); pa = pd.DataFrame(A); ps.to_csv(out / "per_structure.csv", index=False); pa.to_csv(out / "per_atom.csv", index=False)
pd.set_option("display.width", 220)
print(len(ps), "structures,", len(pa), "atoms")
print(ps.groupby("category")[["mae_noref", "mae_refm"]].median().round(4).to_string())
for t in ("noref", "refm"):
    w = ps.sort_values(f"mae_{t}", ascending=False).head(5)[["name", "category", f"mae_{t}", f"max_{t}"]]; print(f"\nlargest mean error ({t}):"); print(w.round(4).to_string(index=False))
    w = ps.sort_values(f"max_{t}", ascending=False).head(3)[["name", f"max_{t}"]]; print(f"largest single-atom error ({t}):", w.round(3).values.tolist())
print("\nglobal MAE (all atoms):  noref %.4f  refm %.4f" % (pa.dq_noref.abs().mean(), pa.dq_refm.abs().mean()))
print("per-structure sum of errors (ML conserves N_e): max |sum| %.3f" % ps.sumerr_refm.abs().max())
