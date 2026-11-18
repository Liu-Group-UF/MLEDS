#!/usr/bin/env python3
"""Add DFT-D3 (zero damping, PBE parameters = VASP IVDW=11) to the saved UMA results so
UMA+D3 is compared with our PBE+D3 DFT on equal footing, for energies AND forces.

torch-dftd reproduces VASP's Edisp to <0.1 meV (checked on CuO bulk, a CuxO slab and
Reaction_46_FS). UMA is not rerun: its forces are read from results/uma/uma_forces.npz.

Run in the `fairchem` env on a GPU:  python 51_uma_add_d3.py
Outputs: results/uma/uma_d3_per_structure.csv, d3_forces.npz
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
from ase.io import read
from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator

from common import REPO, REV, GT_DIR

OUT = REV / "results" / "uma"


def main() -> None:
    df = pd.read_csv(OUT / "uma_per_structure.csv")
    F = np.load(OUT / "uma_forces.npz")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    calc = TorchDFTD3Calculator(xc="pbe", damping="zero", device=device)
    rows, d3f = [], {}
    for i, n in enumerate(df.name):
        t0 = time.time()
        a = read(GT_DIR / n / "POSCAR")
        a.calc = calc
        e_d3 = a.get_potential_energy()
        f_d3 = a.get_forces()
        d3f[n] = f_d3
        f_dft = F[f"{n}|dft"]
        r = {"name": n, "E_d3_torch": e_d3}
        for t in ("oc20", "omat"):
            f = F[f"{n}|{t}"] + f_d3
            r[f"uma_{t}_d3_force_mae"] = float(np.abs(f - f_dft).mean())
            r[f"uma_{t}_d3_force_rmse"] = float(np.sqrt(((f - f_dft) ** 2).mean()))
        rows.append(r)
        print(f"[{i + 1}/{len(df)}] {n}  E_D3={e_d3:.4f}  F_MAE oc20+D3={r['uma_oc20_d3_force_mae'] * 1e3:.1f}"
              f"  omat+D3={r['uma_omat_d3_force_mae'] * 1e3:.1f} meV/A  ({time.time() - t0:.1f}s)", flush=True)
    out = df.merge(pd.DataFrame(rows), on="name")
    out["d3_check_meV"] = (out.E_d3_torch - out.Edisp) * 1e3
    for t in ("oc20", "omat"):
        # UMA + D3 vs full DFT (PBE+D3): identical to the no-D3 energy comparison up to the
        # torch-vs-VASP D3 difference, kept for completeness
        out[f"E_uma_{t}_d3"] = out[f"E_uma_{t}"] + out.E_d3_torch
    out.to_csv(OUT / "uma_d3_per_structure.csv", index=False)
    np.savez_compressed(OUT / "d3_forces.npz", **d3f)
    print(f"max |E_D3(torch) - Edisp(VASP)| = {out.d3_check_meV.abs().max():.2f} meV")


if __name__ == "__main__":
    main()
