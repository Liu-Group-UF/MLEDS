#!/usr/bin/env python3
"""Where do high-error training probes sit?  Fraction of probes with |error| > THR that lie within 2 A of the slab's top/bottom face
('surface', 2 A surface-region criterion) vs the fraction of all probes there.
Input: evaluation_results/readout_s43/train/*.npz (seed-43 model, split_v2 train), atoms from data/mleds.
Writes results/probe_region_fractions.csv."""
import glob, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd

REV = Path(__file__).resolve().parent; REPO = REV.parent
sys.path.insert(0, str(REPO / "py-scripts"))
sys.path.insert(0, str(REPO / "src"))
from utils.data import load_atoms_file  # noqa: E402

THR, SURF = 0.01, 2.0
files = sorted(glob.glob(str(REPO / "evaluation_results/readout_s43/train/*.npz")))
reg_all, reg_hi, samp = Counter(), Counter(), Counter()
rows = []
for i, f in enumerate(files):
    d = np.load(f, allow_pickle=True)
    z = d["probe_xyz"][:, 2]; err = d["abs_error"]; samp[str(d["sampling"])] += 1
    name = Path(f).stem.rsplit("__idx", 1)[0]
    at = load_atoms_file(str(REPO / "data/mleds" / f"{name}_atoms.pkl"))
    za = at.get_positions()[:, 2]; cu = np.array(at.get_atomic_numbers()) == 29
    zc = za[cu] if cu.any() else za
    top, bot = zc.max(), zc.min()
    out = np.maximum(np.maximum(z - top, bot - z), 0.0)
    vac = out > SURF
    surf = (~vac) & ((out > 0) | ((top - z) < SURF) | ((z - bot) < SURF))
    lab = np.where(vac, "vacuum", np.where(surf, "surface", "bulk"))
    hi = err > THR
    for k in ("vacuum", "surface", "bulk"):
        reg_all[k] += int((lab == k).sum()); reg_hi[k] += int(((lab == k) & hi).sum())
    if i % 300 == 0: print(i, len(files), flush=True)
na, nh = sum(reg_all.values()), sum(reg_hi.values())
out = pd.DataFrame([dict(region=k, frac_all=reg_all[k] / na, frac_high_error=reg_hi[k] / nh, n_all=reg_all[k], n_high=reg_hi[k]) for k in ("surface", "bulk", "vacuum")])
print(out.to_string()); print("n probes", na, "n high", nh, "sampling", dict(samp))
out.to_csv(REV / "results/probe_region_fractions.csv", index=False)
