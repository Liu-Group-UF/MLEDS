#!/usr/bin/env python3
"""NMAE of the atomic-superposition (SACD) starting density vs the data/mleds ground truth, 511 test structures (SI Fig. S3).
SACD = CHGCAR written by 03_run_sacd.sh (ground-truth INCAR, ICHARG = 2, ISTART = 0, NELM = 1) in runs/sacd/NAME.
NMAE = 100 sum|rho_SACD - rho_GT| / sum rho_GT  (no renormalisation: both are VASP densities).  Usage: python 62_sacd_nmae.py --task T --ntasks N
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
REV = Path(__file__).resolve().parent; REPO = REV.parent
sys.path.insert(0, str(REV)); sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "py-scripts"))
from common import read_chgcar_density, GT_DIR  # noqa: E402
from mleds_utils import structure_type  # noqa: E402
V3 = REPO / "data/mleds"; SACD = REV / "runs/sacd"
ap = argparse.ArgumentParser(); ap.add_argument("--task", type=int, required=True); ap.add_argument("--ntasks", type=int, required=True); a = ap.parse_args()
fl = [l.strip() for l in (V3 / "filelist.txt").read_text().splitlines() if l.strip()]
names = [fl[i] for i in json.loads((V3 / "split_v2.json").read_text())["test"]]
out = REV / "results/sacd"; out.mkdir(parents=True, exist_ok=True)
rows = []
for n in names[a.task::a.ntasks]:
    try:
        gt = np.load(V3 / f"{n}.npy", mmap_mode="r"); gt = np.asarray(gt[..., 0] if gt.ndim == 4 else gt, dtype=np.float64)
        _, sd = read_chgcar_density(SACD / n / "CHGCAR")
        if sd.shape != gt.shape: raise ValueError(f"grid {sd.shape} vs {gt.shape}")
        rows.append(dict(name=n, category=structure_type(n), nmae_pct=100 * np.abs(sd - gt).sum() / gt.sum(), dN_rel=(sd.sum() - gt.sum()) / gt.sum()))
        print(n, f"{rows[-1]['nmae_pct']:.3f}", flush=True)
    except Exception as e:
        print("FAILED", n, e, flush=True)
with open(out / f"part_{a.task}.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["name", "category", "nmae_pct", "dN_rel"]); w.writeheader(); w.writerows(rows)
