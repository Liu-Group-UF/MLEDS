#!/usr/bin/env python3
"""Universal-MLIP baseline: UMA (uma-s-1p1) energies/forces on the 511 benchmark
structures, against the same SCF DFT reference used for the ML-density non-SCF errors.

uma-s-1p1 has no oc22 head (tasks: oc20, omat, omol, odac, omc), so two heads are run:
  omat : PBE(+U; no U on Cu/O) with MP-compatible PAWs -> closest to our PBE(+D3) setup
  oc20 : RPBE catalysis head
UMA has no dispersion and no D3 package is installed, so:
  energies : compared with E_DFT - Edisp (VASP's D3 energy, from OUTCAR)
  forces   : compared with the DFT forces, which still include D3 (flagged in the output)

DFT reference: dft_gt/{name}/OUTCAR (free energy and forces of the SCF ground truth); ML-density errors: results/nscf/per_structure.csv.
Geometry: dft_gt/{name}/POSCAR.

Run in the `fairchem` env on a GPU:  python 50_uma_benchmark.py
Outputs: results/uma/uma_per_structure.csv, uma_forces.npz
"""
from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd
from ase.io import read

from common import REPO, REV, GT_DIR

OUT = REV / "results" / "uma"
TASKS = ("oc20", "omat")  # oc20 = primary (user choice); omat = PBE-matched context


def edisp(outcar) -> float:
    val = np.nan
    with open(outcar, errors="ignore") as fh:
        for line in fh:
            if "Edisp (eV)" in line:
                val = float(re.findall(r"[-+]?\d+\.\d+", line)[-1])
    return val


def main() -> None:
    import torch
    from fairchem.core import FAIRChemCalculator, pretrained_mlip

    OUT.mkdir(parents=True, exist_ok=True)
    nscf = pd.read_csv(REV / "results/nscf/per_structure.csv").set_index("name")
    names = [l.strip() for l in (REV / "test_names.txt").read_text().splitlines() if l.strip()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = pretrained_mlip.get_predict_unit("uma-s-1p1", device=device)
    calcs = {t: FAIRChemCalculator(predictor, task_name=t) for t in TASKS}
    print(f"device={device}  structures={len(names)}", flush=True)

    rows, forces = [], {}
    for i, n in enumerate(names):
        t0 = time.time()
        atoms = read(GT_DIR / n / "POSCAR")
        ref = read(GT_DIR / n / "OUTCAR", index=-1)
        e_dft, f_dft = ref.get_potential_energy(force_consistent=True), ref.get_forces()
        if f_dft.shape != (len(atoms), 3):
            print(f"SKIP {n}: force shape {f_dft.shape} vs {len(atoms)} atoms", flush=True)
            continue
        ed = edisp(GT_DIR / n / "OUTCAR")
        row = {"name": n, "n_atoms": len(atoms), "formula": atoms.get_chemical_formula(),
               "E_dft": e_dft, "Edisp": ed, "E_dft_noD3": e_dft - ed}
        for el in ("Cu", "O", "C", "H"):
            row[f"n_{el}"] = atoms.get_chemical_symbols().count(el)
        if n in nscf.index:
            row["nscf_dE_per_atom"] = float(nscf.loc[n, "dE_per_atom_meV"]) * 1e-3
            row["nscf_force_mae"] = float(nscf.loc[n, "force_mae_meV_A"]) * 1e-3
        forces[f"{n}|dft"] = f_dft
        for t, calc in calcs.items():
            a = atoms.copy()
            a.calc = calc
            e = a.get_potential_energy()
            f = a.get_forces()
            row[f"E_uma_{t}"] = e
            row[f"uma_{t}_force_mae"] = float(np.abs(f - f_dft).mean())
            row[f"uma_{t}_force_rmse"] = float(np.sqrt(((f - f_dft) ** 2).mean()))
            forces[f"{n}|{t}"] = f
        rows.append(row)
        print(f"[{i + 1}/{len(names)}] {n}  N={len(atoms)}  "
              f"dE_oc20/at={(row['E_uma_oc20'] - row['E_dft_noD3']) / len(atoms) * 1e3:+.1f} meV  "
              f"F_MAE oc20={row['uma_oc20_force_mae'] * 1e3:.1f} meV/A  ({time.time() - t0:.1f}s)",
              flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "uma_per_structure.csv", index=False)
    np.savez_compressed(OUT / "uma_forces.npz", **forces)
    print(f"wrote {OUT / 'uma_per_structure.csv'} ({len(df)} rows)")


if __name__ == "__main__":
    main()
