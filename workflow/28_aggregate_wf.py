#!/usr/bin/env python3
"""Aggregate the LVHAR work-function runs (24_run_wf_lvhar.sh) and the oracle-D runs (27_run_oracle.sh).

WF = V_vac(side) - E_F, V_vac from the planar-averaged LOCPOT (25_planar_potential.vacuum_levels, one procedure for every WF), on both
surface-normal ends of each slab.  GT = converged-density non-SCF run, ML = ML-density non-SCF run (same INCAR).
Outputs: results/wf_s43/per_slab.csv (gt/ml/error per end), results/oracleD_s43/per_slab.csv (+ ML and oracle-D per end).
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd

REV = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("pp", REV / "25_planar_potential.py"); pp = importlib.util.module_from_spec(spec); spec.loader.exec_module(pp)


def wf_of(run: Path):
    f = run / "planar_potential.npz"; r = run / "RESULT.txt"
    if not (f.exists() and r.exists()):
        return None
    ef = float(re.search(r"E-fermi\s*:\s*(-?[\d.]+)", r.read_text()).group(1))
    z = np.load(f); v = pp.vacuum_levels(z["vbar"], float(z["c"]), z["frac_z"])
    return dict(up=v["v_upper"] - ef, lo=v["v_lower"] - ef, ef=ef, step=v["step_A"], gap=v["gap_A"])


def main() -> None:
    cat = pd.read_csv(REV / "results/eval/s43/per_structure.csv")[["name", "category"]].set_index("name").category
    rows = []
    for n in [l.strip() for l in open(REV / "wf_slab_names.txt") if l.strip()]:
        g, m = wf_of(REV / "runs/wf_lvhar_s43" / n / "gt"), wf_of(REV / "runs/wf_lvhar_s43" / n / "ml")
        if g is None or m is None:
            rows.append(dict(name=n, category=cat.get(n), status="missing")); continue
        rows.append(dict(name=n, category=cat.get(n), status="ok", wf_up_gt=g["up"], wf_lo_gt=g["lo"], wf_up_ml=m["up"], wf_lo_ml=m["lo"],
                         step_gt=g["step"], step_ml=m["step"], gap=g["gap"]))
    df = pd.DataFrame(rows)
    for s in ("up", "lo"):
        df[f"err_{s}"] = df[f"wf_{s}_ml"] - df[f"wf_{s}_gt"]
    out = REV / "results/wf_s43"; out.mkdir(parents=True, exist_ok=True); df.to_csv(out / "per_slab.csv", index=False)
    ok = df[df.status == "ok"]
    both = pd.concat([ok.err_up.abs(), ok.err_lo.abs()]).dropna() * 1000
    print(f"WF: {len(ok)}/{len(df)} slabs ok; NaN ends up {ok.err_up.isna().sum()} lo {ok.err_lo.isna().sum()}")
    print("per-end |err| (meV): median %.0f, mean %.0f, max %.0f" % (both.median(), both.mean(), both.max()))
    for c, g in ok.groupby("category"):
        e = pd.concat([g.err_up.abs(), g.err_lo.abs()]).dropna() * 1000
        print(f"  {c:28s} n_ends={len(e):4d} median {e.median():6.0f} meV  max {e.max():6.0f}")
    # oracle-D subset
    rows = []
    for n in [l.strip() for l in open(REV / "oracle_names.txt") if l.strip()]:
        o = wf_of(REV / "runs/oracleD_s43" / n)
        r = df[df.name == n]
        if o is None or r.empty or r.iloc[0].status != "ok":
            rows.append(dict(name=n, status="missing")); continue
        r = r.iloc[0]
        rows.append(dict(name=n, category=r.category, status="ok", wf_up_gt=r.wf_up_gt, wf_lo_gt=r.wf_lo_gt, wf_up_ml=r.wf_up_ml, wf_lo_ml=r.wf_lo_ml,
                         wf_up_or=o["up"], wf_lo_or=o["lo"]))
    od = pd.DataFrame(rows)
    for s in ("up", "lo"):
        od[f"err_ml_{s}"] = od[f"wf_{s}_ml"] - od[f"wf_{s}_gt"]; od[f"err_or_{s}"] = od[f"wf_{s}_or"] - od[f"wf_{s}_gt"]
    out = REV / "results/oracleD_s43"; out.mkdir(parents=True, exist_ok=True); od.to_csv(out / "per_slab.csv", index=False)
    k = od[od.status == "ok"]
    ml = pd.concat([k.err_ml_up.abs(), k.err_ml_lo.abs()]).dropna() * 1000; orc = pd.concat([k.err_or_up.abs(), k.err_or_lo.abs()]).dropna() * 1000
    print(f"oracle-D: {len(k)}/{len(od)} slabs; per-end |WF err| median ML {ml.median():.0f} -> oracle {orc.median():.0f} meV; mean {ml.mean():.0f} -> {orc.mean():.0f}; max {ml.max():.0f} -> {orc.max():.0f}")
    print("  slabs improved: %d / %d ends" % ((orc.values < ml.values).sum() if len(orc) == len(ml) else -1, len(ml)))


if __name__ == "__main__":
    main()
