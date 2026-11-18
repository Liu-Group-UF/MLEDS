#!/usr/bin/env python3
"""Bader charges of GT and ML-predicted densities, both in the data/mleds frame, 511 test structures.

GT  = dft_gt/NAME/CHGCAR;  ML = full-grid prediction of the seed-43
model (seed 43) in the same frame, rescaled to the GT electron count.  AECCAR0 (PAW core, structure-only) comes from a NELM=1 LAECHG run
with the GT INCAR (31_run_bader.sh).  Four partitions per structure (electrons per atom, ACF.dat CHARGE):
  gt_noref / ml_noref   valence density only                       (manuscript convention)
  gt_refm  / ml_refm    -ref AECCAR0 + that same valence density   (matched all-electron reference; no reference-construction floor)
Usage: python 31_bader.py --name NAME --rundir RUN --ml-npy cubes/NAME.npy   (RUN holds CHGCAR (GT), AECCAR0, POSCAR)
"""
import argparse, json, os, subprocess, sys
from pathlib import Path
import numpy as np

REV = Path(__file__).resolve().parent
sys.path.insert(0, str(REV)); sys.path.insert(0, str(REV.parent)); sys.path.insert(0, str(REV.parent / "py-scripts"))
from common import read_chgcar_density  # noqa: E402
from mleds_utils import write_chgcar_for_bader  # noqa: E402

BADER = os.environ.get("BADER_EXE", "bader"); CHGSUM = os.environ.get("CHGSUM_PL", "chgsum.pl")   # VTST tools chgsum.pl: set CHGSUM_PL=/path/to/chgsum.pl


def sh(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode: raise RuntimeError(f"{' '.join(cmd)} failed:\n{r.stdout}\n{r.stderr}")


def bader(run, tag, chgcar, ref):
    d = run / f"bader_{tag}"; d.mkdir(exist_ok=True)
    for f in {chgcar, ref} - {None}:
        if not (d / f).exists(): os.symlink(run / f, d / f)
    sh([BADER, chgcar] + (["-ref", ref] if ref else []), d)
    q = [float(l.split()[4]) for l in (d / "ACF.dat").read_text().splitlines() if l.split() and l.split()[0].isdigit() and len(l.split()) >= 5]
    for f in d.iterdir():
        if f.name != "ACF.dat": f.unlink()
    return np.array(q)


ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--rundir", type=Path, required=True)
ap.add_argument("--ml-npy", type=Path, required=True); a = ap.parse_args()
run = a.rundir.resolve()
cell, gt = read_chgcar_density(run / "CHGCAR")
ml = np.asarray(np.load(a.ml_npy), dtype=np.float64)
if ml.ndim == 4: ml = ml[..., 0]
if ml.shape != gt.shape: raise SystemExit(f"grid mismatch ML {ml.shape} vs GT {gt.shape}")
ml *= gt.sum() / ml.sum()
write_chgcar_for_bader(ml, run / "CHGCAR", run / "ML_CHGCAR")
sh(["perl", CHGSUM, "AECCAR0", "CHGCAR"], run); os.replace(run / "CHGCAR_sum", run / "REF_GT")
sh(["perl", CHGSUM, "AECCAR0", "ML_CHGCAR"], run); os.replace(run / "CHGCAR_sum", run / "REF_ML")
res = dict(name=a.name, gt_noref=bader(run, "gt_noref", "CHGCAR", None), gt_refm=bader(run, "gt_refm", "CHGCAR", "REF_GT"),
           ml_noref=bader(run, "ml_noref", "ML_CHGCAR", None), ml_refm=bader(run, "ml_refm", "ML_CHGCAR", "REF_ML"))
L = (run / "POSCAR").read_text().split("\n")
res["element"] = sum([[e] * int(k) for e, k in zip(L[5].split(), L[6].split())], [])
(run / "bader.json").write_text(json.dumps({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in res.items()}))
for g, m in (("gt_noref", "ml_noref"), ("gt_refm", "ml_refm")):
    e = np.abs(res[m] - res[g]); print(f"{a.name}: {m} vs {g}: MAE {e.mean():.4f}  max {e.max():.3f}")
