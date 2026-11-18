#!/usr/bin/env python3
"""Bootstrap 95% confidence intervals (1000 resamples, seed 0) of the Spearman correlations between four density-error descriptors
and the four property errors (SI Robustness checks).  Reads the same table as the manuscript figures (60_manuscript_figs.load_all) and
results/descriptors/descriptors_per_structure.csv.  Writes results/descriptor_spearman_bootstrap.csv  (--out to change)."""
import argparse, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

REV = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(REV / "results/descriptor_spearman_bootstrap.csv")); a = ap.parse_args()
spec = importlib.util.spec_from_file_location("m", REV / "60_manuscript_figs.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
df = m.load_all(); de = pd.read_csv(REV / "results/descriptors/descriptors_per_structure.csv")
df = df.drop(columns=[c for c in de.columns if c not in ("name", "category", "n_atoms") and c in df.columns]).merge(de.drop(columns=["category", "n_atoms"]), on="name", how="left")
rng = np.random.default_rng(0); out = []
for y in ("abs_dE", "force_mae_meV_A", "wf_err", "abs_dmu"):
    for x in ("E2_HX_per_atom_meV", "E_H_per_atom_meV", "l1_err", "planar_abs_err"):
        s = df[[x, y, "category"]].dropna(); s = s[(s[y] > 0) & (s[x] > 0)].reset_index(drop=True)
        r0 = spearmanr(s[x], s[y])[0]; bs = []
        for _ in range(1000):
            b = s.iloc[rng.integers(0, len(s), len(s))]; bs.append(spearmanr(b[x], b[y])[0])
        lo, hi = np.percentile(bs, [2.5, 97.5]); out.append((y, x, len(s), round(r0, 3), round(lo, 3), round(hi, 3))); print(out[-1])
pd.DataFrame(out, columns=["property", "descriptor", "n", "spearman", "ci_lo", "ci_hi"]).to_csv(a.out, index=False)
