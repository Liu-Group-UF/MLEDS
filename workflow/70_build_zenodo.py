#!/usr/bin/env python3
"""Stage the Zenodo version-2 deposit in OUT (default ../../zenodo_v2, i.e. outside the git checkout).

  ground_truth_densities/gt_densities_partNN_of_MM.tar   NAME.npy (float32, 3-D, e/A^3) + NAME_atoms.pkl for all 1,888 structures
  ml_predicted_densities/ml_predicted_partNN_of_MM.tar   NAME.npy (float32, 3-D, e/A^3, raw prediction) for the 511 test structures
  structures/dft_inputs.tar                              NAME/{POSCAR,INCAR,KPOINTS} of all 1,888 ground-truth calculations (centred slabs)
  model/mleds_s43.pt, manifests/, results/ (see 69_collect_results.py), README.md, zenodo_metadata.json, checksums.sha256
Ground-truth arrays are the training labels in data/mleds (float64, 2 channels, second channel identically zero) stored as float32 / 1 channel.
Each part is an independent, uncompressed tar.  Usage: python 70_build_zenodo.py [--out DIR] [--part-gb 4.5] [--jobs 8]"""
import argparse, hashlib, io, json, shutil, sys, tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

REV = Path(__file__).resolve().parent; REPO = REV.parent
REL = REPO
GT = REPO / "data/mleds"
PRED = REPO / "evaluation_results/fullgrid_s43/cubes"


def npy_bytes(a):
    b = io.BytesIO(); np.save(b, a); return b.getvalue()


def add_bytes(tf, name, data):
    ti = tarfile.TarInfo(name); ti.size = len(data); ti.mtime = 1763337600; ti.mode = 0o644
    tf.addfile(ti, io.BytesIO(data))


def build_gt_part(args):
    path, names = args
    qc = []
    with tarfile.open(path, "w") as tf:
        for n in names:
            a = np.load(GT / f"{n}.npy", mmap_mode="r")
            assert a.ndim == 4 and a.shape[-1] == 2, (n, a.shape)
            zero = float(np.abs(a[..., 1]).max())
            if zero != 0.0:
                raise SystemExit(f"{n}: second channel is not zero ({zero})")
            add_bytes(tf, f"{n}.npy", npy_bytes(np.ascontiguousarray(a[..., 0], dtype=np.float32)))
            tf.add(GT / f"{n}_atoms.pkl", arcname=f"{n}_atoms.pkl")
            qc.append((n, a.shape[:3]))
    return path, qc


def build_pred_part(args):
    path, names = args
    bad = []
    with tarfile.open(path, "w") as tf:
        for n in names:
            p = np.load(PRED / f"{n}.npy", mmap_mode="r")
            g = np.load(GT / f"{n}.npy", mmap_mode="r")
            if p.shape != g.shape[:3]:
                bad.append((n, p.shape, g.shape[:3]))
            add_bytes(tf, f"{n}.npy", npy_bytes(np.ascontiguousarray(p, dtype=np.float32)))
    return path, bad


def split_parts(names, per_name_gb, part_gb):
    parts, cur, size = [], [], 0.0
    for n in names:
        if cur and size + per_name_gb[n] > part_gb:
            parts.append(cur); cur, size = [], 0.0
        cur.append(n); size += per_name_gb[n]
    if cur: parts.append(cur)
    return parts


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""): h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO.parent / "zenodo_v2")); ap.add_argument("--part-gb", type=float, default=4.5)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--small-only", action="store_true", help="refresh README, metadata, manifests, results, model and structures only; keep the density tars and reuse their checksums")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    st = pd.read_csv(REL / "data/mleds/structures.csv")
    names = list(st.name); test = list(st[st.split == "test"].name)
    assert len(names) == 1888 and len(test) == 511
    for d in ("ground_truth_densities", "ml_predicted_densities", "structures", "model", "manifests", "results"):
        (out / d).mkdir(exist_ok=True)

    # small files
    shutil.copy2(REL / "checkpoints/mleds_s43.pt", out / "model/mleds_s43.pt")
    for f in ("filelist.txt", "split_v2.json", "probe_counts.csv", "structures.csv"):
        shutil.copy2(REL / "data/mleds" / f, out / "manifests" / f)
    (out / "manifests/test_structures.txt").write_text("\n".join(test) + "\n")
    res = REV / "results_release"   # built by 69_collect_results.py
    if not res.is_dir(): raise SystemExit("run 69_collect_results.py first")
    for f in sorted(res.iterdir()): shutil.copy2(f, out / "results" / f.name)
    shutil.copy2(REPO / "zenodo/README.md", out / "README.md")
    shutil.copy2(REPO / "zenodo/metadata.json", out / "zenodo_metadata.json")

    # structures: POSCAR/INCAR/KPOINTS, with a check against the atoms the densities were generated on
    with tarfile.open(out / "structures/dft_inputs.tar", "w") as tf:
        for n in names:
            for f in ("POSCAR", "INCAR", "KPOINTS"):
                tf.add(REL / "data/dft_inputs" / n / f, arcname=f"{n}/{f}")
    try:
        import pickle
        from ase.io import read
        mism = []
        for n in names:
            at = pickle.load(open(GT / f"{n}_atoms.pkl", "rb")); po = read(REL / "data/dft_inputs" / n / "POSCAR")
            d = np.abs(np.asarray(at.cell) - np.asarray(po.cell)).max()
            dz = np.abs(np.sort(at.get_positions()[:, 2]) - np.sort(po.get_positions()[:, 2])).max() if len(at) == len(po) else 99
            if d > 1e-4 or dz > 1e-3: mism.append((n, float(d), float(dz)))
        print("POSCAR vs atoms.pkl mismatches:", len(mism), mism[:10], flush=True)
        (out / "structures/poscar_check.json").write_text(json.dumps(mism))
    except Exception as e:  # noqa: BLE001
        print("POSCAR check skipped:", e, flush=True)

    if a.small_only:
        old = {l.split("  ", 1)[1]: l.split("  ", 1)[0] for l in (out / "checksums.sha256").read_text().splitlines() if "  " in l}
        sums = []
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.name != "checksums.sha256":
                rel = str(p.relative_to(out)); big = p.suffix == ".tar" and p.stat().st_size > 1e8
                sums.append(f"{old[rel] if big and rel in old else sha256(p)}  {rel}")
        (out / "checksums.sha256").write_text("\n".join(sums) + "\n"); print(len(sums), "files, checksums refreshed"); return

    # densities
    sz = {n: int(np.prod(np.load(GT / f"{n}.npy", mmap_mode="r").shape[:3])) * 4 / 1e9 for n in names}
    gt_parts = split_parts(names, sz, a.part_gb); pr_parts = split_parts(test, sz, a.part_gb)
    jobs = [(out / "ground_truth_densities" / f"gt_densities_part{i+1:02d}_of_{len(gt_parts):02d}.tar", p) for i, p in enumerate(gt_parts)]
    pjobs = [(out / "ml_predicted_densities" / f"ml_predicted_part{i+1:02d}_of_{len(pr_parts):02d}.tar", p) for i, p in enumerate(pr_parts)]
    print(len(jobs), "GT parts,", len(pjobs), "prediction parts", flush=True)
    with ProcessPoolExecutor(a.jobs) as ex:
        for path, _ in ex.map(build_gt_part, jobs): print("done", path.name, flush=True)
        for path, bad in ex.map(build_pred_part, pjobs):
            print("done", path.name, "shape mismatches:", bad, flush=True)

    sums = [f"{sha256(p)}  {p.relative_to(out)}" for p in sorted(out.rglob("*")) if p.is_file() and p.name != "checksums.sha256"]
    (out / "checksums.sha256").write_text("\n".join(sums) + "\n")
    tot = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"total {tot/1e9:.2f} GB in {len(sums)} files")


if __name__ == "__main__":
    main()
