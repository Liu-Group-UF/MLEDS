#!/usr/bin/env python3
"""Work function of the SCF re-convergence check (24_run_wf_scf_check.sh, runs/wf_scf_check) against the non-SCF reference on the converged
DFT density (runs/wf_lvhar_s43/NAME/gt) for the slabs in wf_scf_check_names.txt, and the ML error with either reference (meV).
Writes results/wf_scf_vs_nonscf_check.csv  (--out to change)."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd

REV = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(REV / "results/wf_scf_vs_nonscf_check.csv")); a = ap.parse_args()
src = open(REV / "28_aggregate_wf.py").read().split("def main")[0]
ns = {}; exec(compile(src.replace("REV = Path(__file__).resolve().parent", f"REV = Path({str(REV)!r})"), "agg", "exec"), ns)
wf_of = ns["wf_of"]
ev = pd.read_csv(REV / "results/eval/s43/per_structure.csv").set_index("name").category
rows = []
# the largest-error Cu_xO slab was checked earlier with 26_run_locpot_gt_scf.sh (runs/locpot_s43/NAME_gtscf); the other slabs with 24_run_wf_scf_check.sh
jobs = [(n, REV / f"runs/wf_scf_check/{n}") for n in [l.strip() for l in open(REV / "wf_scf_check_names.txt") if l.strip()]]
jobs.append(("CuxO_Cu211_2x2xc_43", REV / "runs/locpot_s43/CuxO_Cu211_2x2xc_43_gtscf"))
for n, scf_dir in jobs:
    s = wf_of(scf_dir); g = wf_of(REV / f"runs/wf_lvhar_s43/{n}/gt"); m = wf_of(REV / f"runs/wf_lvhar_s43/{n}/ml")
    if s is None or g is None: print("missing", n); continue
    rows.append(dict(name=n, cat=ev[n], up_scf=s["up"], up_ns=g["up"], lo_scf=s["lo"], lo_ns=g["lo"], d_up=(s["up"] - g["up"]) * 1000, d_lo=(s["lo"] - g["lo"]) * 1000,
                     err_ml_vs_ns_up=(m["up"] - g["up"]) * 1000, err_ml_vs_scf_up=(m["up"] - s["up"]) * 1000,
                     err_ml_vs_ns_lo=(m["lo"] - g["lo"]) * 1000, err_ml_vs_scf_lo=(m["lo"] - s["lo"]) * 1000))
d = pd.DataFrame(rows); d["absd"] = d[["d_up", "d_lo"]].abs().max(axis=1)
print(d.groupby("cat").absd.agg(["count", "median", "max"]).round(1)); print("all", d.absd.median(), d.absd.max())
d.to_csv(a.out, index=False)
