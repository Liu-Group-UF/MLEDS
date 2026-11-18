#!/usr/bin/env python3
"""Planar-averaged electrostatic potential -> vacuum level on each side of a slab.

VASP's own "vacuum level on the upper side and lower side" line is unreliable for some
non-SCF runs on ML densities (identical upper/lower values, multi-eV jumps), so every
work function in the revision is taken from LOCPOT with this one procedure:

  1. planar-average LOCPOT (LVHAR=.TRUE.: Hartree + ionic) along z
  2. locate the vacuum gap from the planar-averaged CHGCAR-free criterion
     (potential within 1 eV of its vacuum maximum is not used; instead the gap is
     the longest run of planes farther than --edge A from every atom)
  3. the dipole-correction step is the largest |dV/dz| inside the gap
  4. V_vac(side) = median potential over the gap on that side of the step,
     excluding --pad A next to the step and to the gap edges

Usage:
  python 25_planar_potential.py --locpot run/LOCPOT --save run/planar_potential.npz
  python 25_planar_potential.py --npz run/planar_potential.npz          (re-analyse)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def read_locpot_planar(path: Path):
    with open(path) as fh:
        lines = fh.readlines()
    scale = float(lines[1].split()[0])
    cell = np.array([[float(x) for x in lines[i].split()] for i in (2, 3, 4)]) * scale
    counts = [int(x) for x in lines[6].split()]
    nat = sum(counts)
    r = 8 if lines[7].strip().lower().startswith("s") else 7
    direct = lines[r].strip().lower().startswith("d")
    pos = np.array([[float(x) for x in lines[r + 1 + i].split()[:3]] for i in range(nat)])
    frac_z = pos[:, 2] if direct else np.linalg.solve(cell.T, pos.T).T[:, 2]
    r += 1 + nat
    while not lines[r].strip():
        r += 1
    ng = [int(x) for x in lines[r].split()]
    r += 1
    n = ng[0] * ng[1] * ng[2]
    vals = []
    while len(vals) < n:
        vals.extend(lines[r].split())
        r += 1
    v = np.array(vals[:n], dtype=np.float64).reshape(ng, order="F")
    return v.mean(axis=(0, 1)), cell[2, 2], np.mod(frac_z, 1.0)


NO_STEP_EV = 0.02   # below this the dipole step is indistinguishable from noise


def vacuum_levels(vbar: np.ndarray, c: float, frac_z: np.ndarray,
                  edge: float = 3.0, pad: float = 1.5) -> dict:
    nz = vbar.size
    z = np.arange(nz) * c / nz
    # distance (periodic, along z) from each plane to the nearest atom
    dzs = np.abs(z[:, None] - frac_z[None, :] * c)
    dzs = np.minimum(dzs, c - dzs).min(axis=1)
    gap = dzs > edge
    # longest periodic run of gap planes
    best, start, i = 0, 0, 0
    g2 = np.concatenate([gap, gap])
    while i < nz:
        if g2[i]:
            j = i
            while j < i + nz and g2[j]:
                j += 1
            if j - i > best:
                best, start = j - i, i
            i = j
        else:
            i += 1
    idx = (start + np.arange(best)) % nz
    seg = vbar[idx]
    step = int(np.argmax(np.abs(np.diff(seg)))) if best > 2 else 0
    npad = max(1, int(round(pad / (c / nz))))
    left = seg[: max(step - npad + 1, 0)]
    right = seg[min(step + npad + 1, best):]
    # the gap starts just above the TOP surface of the slab (moving up in z from the slab,
    # wrapping through the cell boundary), so 'left' is the upper-side vacuum
    step_ev = float(abs(seg[step + 1] - seg[step])) if best > 2 else np.nan
    v_up = float(np.median(left)) if left.size >= 3 else np.nan
    v_lo = float(np.median(right)) if right.size >= 3 else np.nan
    # symmetric slab: no dipole step (< NO_STEP_EV), so the 'largest step' is a noise point that can sit at a gap edge and leave one side empty;
    # both ends then share one vacuum level, the median over the gap interior
    if (np.isnan(v_up) or np.isnan(v_lo)) and step_ev < NO_STEP_EV and best - 2 * npad >= 3:
        v_up = v_lo = float(np.median(seg[npad: best - npad]))
    return {
        "gap_A": best * c / nz,
        "step_A": step_ev,
        "v_upper": v_up,
        "v_lower": v_lo,
        "n_upper": int(left.size),
        "n_lower": int(right.size),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--locpot", type=Path)
    ap.add_argument("--npz", type=Path)
    ap.add_argument("--save", type=Path)
    a = ap.parse_args()
    if a.locpot:
        vbar, c, fz = read_locpot_planar(a.locpot)
        if a.save:
            np.savez_compressed(a.save, vbar=vbar, c=c, frac_z=fz)
    else:
        d = np.load(a.npz)
        vbar, c, fz = d["vbar"], float(d["c"]), d["frac_z"]
    print(vacuum_levels(vbar, c, fz))


if __name__ == "__main__":
    main()
