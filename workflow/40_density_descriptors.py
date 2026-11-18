#!/usr/bin/env python3
"""Library of density-error descriptors (imported by 41_descriptors.py).

Error-based, second-order energy descriptors (the Harris-Foulkes non-SCF energy error is second order in
delta_rho = rho_ML - rho_GT):
  hartree_energy(drho, cell)            E_H[drho] = 0.5 * int int drho(r) drho(r') / |r - r'|  (periodic, G != 0)        [eV]
  exchange_second_order(drho, rho, dV)  E_x^(2)   = 0.5 * int f_x^LDA(rho_GT) drho^2, f_x = d2 E_x^LDA / d rho^2        [eV]
                                        (exchange-only LDA kernel; negative; rho clipped at 1e-4 e/A^3)
Reduced density gradient (grad_mag, C_TF): s = |grad rho| / (2 (3 pi^2)^(1/3) rho^(4/3)).
sphere_mask: grid points inside any PAW augmentation sphere (r < RCORE of that element, from the POTCAR).
"""
from __future__ import annotations

import numpy as np

from common import K_E

BOHR = 0.529177210903
HARTREE = 27.211386245988
C_TF = 2 * (3 * np.pi ** 2) ** (1 / 3)


def hartree_energy(drho: np.ndarray, cell: np.ndarray) -> float:
    vol = abs(np.linalg.det(cell))
    rec = 2 * np.pi * np.linalg.inv(cell).T
    ck = np.fft.fftn(drho) / drho.size
    f = [np.fft.fftfreq(n, 1 / n) for n in drho.shape]
    G2 = np.zeros(drho.shape)
    for i in range(3):  # |G|^2 assembled without a (nx,ny,nz,3) array
        Gi = (f[0][:, None, None] * rec[0, i] + f[1][None, :, None] * rec[1, i]
              + f[2][None, None, :] * rec[2, i])
        G2 += Gi ** 2
    G2[0, 0, 0] = np.inf
    return float(0.5 * 4 * np.pi * K_E * vol * (np.abs(ck) ** 2 / G2).sum())


def exchange_second_order(drho: np.ndarray, rho: np.ndarray, dV: float) -> float:
    """0.5 * int f_x(rho) drho^2 with the LDA exchange kernel, in eV."""
    cx = 0.75 * (3 / np.pi) ** (1 / 3)  # Hartree * bohr, E_x = -cx int rho^(4/3)
    r_au = np.clip(rho, 1e-4, None) * BOHR ** 3  # e/bohr^3
    d_au = drho * BOHR ** 3
    fx = -(4 / 9) * cx * r_au ** (-2 / 3)
    return float(0.5 * (fx * d_au ** 2).sum() * dV / BOHR ** 3 * HARTREE)


def grad_mag(rho: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """|grad rho| by periodic central differences, fractional -> Cartesian."""
    inv = np.linalg.inv(cell)  # columns map fractional derivative to Cartesian
    d = [(np.roll(rho, -1, a) - np.roll(rho, 1, a)) * (rho.shape[a] / 2.0) for a in range(3)]
    g = np.zeros(rho.shape + (3,), dtype=np.float32)
    for a in range(3):
        g += d[a][..., None].astype(np.float32) * inv[:, a].astype(np.float32)
    return np.linalg.norm(g, axis=-1)


def sphere_mask(shape, cell, elems, pos, direct, rcore) -> np.ndarray:
    """True for grid points inside any augmentation sphere (minimum image)."""
    frac = pos if direct else np.linalg.solve(cell.T, pos.T).T
    mask = np.zeros(shape, dtype=bool)
    nvec = np.array(shape)
    # a sphere of radius rc spans rc*|b_a| in fractional coordinate a (b = reciprocal rows)
    bnorm = np.linalg.norm(np.linalg.inv(cell).T, axis=1)
    for e, f in zip(elems, frac % 1.0):
        rc = rcore[e]
        half = np.minimum(np.ceil(rc * bnorm * nvec).astype(int) + 1, nvec // 2)
        c = np.round(f * nvec).astype(int)
        idx = [np.arange(c[a] - half[a], c[a] + half[a] + 1) for a in range(3)]
        fi = [i / nvec[a] for a, i in enumerate(idx)]
        df = np.stack(np.meshgrid(*fi, indexing="ij"), -1) - f
        df -= np.round(df)
        dist = np.linalg.norm(df @ cell, axis=-1)
        ii = np.ix_(*(i % nvec[a] for a, i in enumerate(idx)))
        mask[ii] |= dist < rc
    return mask
