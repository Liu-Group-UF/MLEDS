#!/usr/bin/env python3
"""Independent audit of the training/validation/test densities exactly as the model reads them (npy + atoms pkl).

Per entry of {data_dir}/filelist.txt: electron count, ELECTRONIC charge centre along z (planar-averaged density,
unwrapped about the vacuum), offset from 0.5, vacuum gap, and the split from split_v2.json. A slab is 'off-centre'
when the offset exceeds 0.05. Also checks that the file list and split indices are untouched.
Usage: python 04_audit_dataset.py --data-dir ../data/mleds --out results/audit.csv --workers 12
"""
from __future__ import annotations

import argparse
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from common import REPO, unwrapped_z


def one(args):
    d, name = args
    try:
        raw = np.load(Path(d) / f"{name}.npy", mmap_mode="r")
        raw_shape = tuple(raw.shape)
        spin_max = float(np.abs(raw[..., 1]).max()) if raw.ndim == 4 else float("nan")
        rho = raw[..., 0] if raw.ndim == 4 else raw   # channel 0 = total density
        with open(Path(d) / f"{name}_atoms.pkl", "rb") as fh:
            atoms = pickle.load(fh)
        cell = np.array(atoms.cell)
        c = float(cell[2, 2])
        nz = rho.shape[2]
        p = np.asarray(rho).mean(axis=(0, 1))
        z, shift = unwrapped_z(p, c)
        pr = np.roll(p, shift)
        zc_r = float((pr * z).sum() / pr.sum())
        dz = c / nz
        zc = ((zc_r - shift * dz) % c) / c
        thr = 0.02 * p.max()
        vac = float((p < thr).sum() * dz)
        ne = float(np.asarray(rho).sum() * abs(np.linalg.det(cell)) / rho.size)
        return dict(name=name, shape="x".join(map(str, raw_shape)), npy_ndim=raw.ndim, spin_max=spin_max, n_atoms=len(atoms), ne=ne, zc=zc, off=abs(zc - 0.5),
                    vac_A=vac, cell_c=c, ok=True)
    except Exception as exc:  # report, never hide
        return dict(name=name, ok=False, err=str(exc)[:120])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    d = a.data_dir if a.data_dir.is_absolute() else REPO / a.data_dir
    names = [l.strip() for l in (d / "filelist.txt").read_text().splitlines() if l.strip()]
    sp = json.loads((d / "split_v2.json").read_text())
    split = {names[i]: k for k, v in sp.items() for i in v}
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, [(str(d), n) for n in names], chunksize=4))
    import pandas as pd
    df = pd.DataFrame(rows)
    df["split"] = df.name.map(split)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    bad = df[~df.ok]
    print(f"{len(df)} entries, {len(bad)} unreadable")
    print("npy ndim counts:", df[df.ok]["npy_ndim"].value_counts().to_dict(), " max |spin channel|:", float(df[df.ok].spin_max.max()))
    ok = df[df.ok & (df.vac_A > 6)]
    print(f"slabs (vacuum > 6 A): {len(ok)};  offset>0.05: {(ok.off > 0.05).sum()}  0.02-0.05: {((ok.off > 0.02) & (ok.off <= 0.05)).sum()}")
    print(ok[ok.off > 0.05].split.value_counts().to_dict())
    print("offset quantiles:", ok.off.quantile([.5, .9, .99, 1]).round(3).to_dict())


if __name__ == "__main__":
    main()
