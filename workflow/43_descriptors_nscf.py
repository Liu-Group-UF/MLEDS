#!/usr/bin/env python3
"""Do density-error descriptors of the trained model track its non-SCF energy and force errors?

Descriptors: results/descriptors/descriptors_per_structure.csv (41_descriptors.py, 511 structures)
Targets    : |dE|/atom and force MAE from results/nscf/per_structure.csv (23_nscf_eval.py)
Statistics as in 42_correlations.py: Spearman pooled, within category, eta2 (category share), per category (n >= 20).
Writes results/descriptors/corr_nscf.csv, figures/descriptors_new_nscf.{png,pdf,svg}
"""
from __future__ import annotations

import importlib.util

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import REV  # noqa: E402

spec = importlib.util.spec_from_file_location("c31", REV / "42_correlations.py")
c31 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c31)
from plot_style import savefig  # noqa: E402

D = REV / "results/descriptors"
TG = {"abs_dE": r"$|\Delta E|$/atom", "force_mae": "Force MAE"}


def main() -> None:
    desc = pd.read_csv(D / "descriptors_per_structure.csv")
    ev = pd.read_csv(REV / "results/nscf/per_structure.csv")[["name", "dE_per_atom_meV", "force_mae_meV_A"]]
    df = desc.merge(ev, on="name", how="inner")
    df["abs_dE"] = df.dE_per_atom_meV.abs()
    df["force_mae"] = df.force_mae_meV_A
    print(f"{len(df)} structures with descriptors and non-SCF results")
    cats = [c for c, n in df.category.value_counts().items() if n >= 20]
    descs = list(c31.DESC)
    ct = c31.corr_table(df, list(TG), descs, cats)
    ct.to_csv(D / "corr_nscf.csv", index=False)
    pd.set_option("display.width", 250)
    for t in TG:
        print(f"\n=== target {t} ===")
        print(ct[ct.target == t].drop(columns="target").set_index("descriptor").to_string())

    fig, axes = plt.subplots(1, 3, figsize=(21, 7), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    for ax, col in zip(axes[:2], ("rho_pooled", "rho_within")):
        M = np.array([[ct[(ct.target == t) & (ct.descriptor == d)][col].iloc[0] for t in TG] for d in descs])
        im = ax.imshow(M, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
        ax.set_xticks(range(len(TG)), list(TG.values()), rotation=30, ha="right", fontsize=17)
        ax.set_yticks(range(len(descs)), [c31.DESC[d] for d in descs] if col == "rho_pooled" else [""] * len(descs), fontsize=16)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=14)
        ax.set_xlabel("pooled" if col == "rho_pooled" else "within category", fontsize=19)
    cb = fig.colorbar(im, ax=axes[:2], shrink=0.8, pad=0.01)
    cb.set_label(r"Spearman $\rho$", fontsize=18)
    cb.ax.tick_params(labelsize=15)
    # scatter: best non-trivial descriptor (largest |within|) for |dE|/atom
    s = ct[(ct.target == "abs_dE") & (~ct.descriptor.isin(["n_atoms"]))]
    d = s.reindex(s.rho_within.abs().sort_values(ascending=False).index).descriptor.iloc[0]
    ax = axes[2]
    for c, g in df.groupby("category"):
        ax.scatter(g[d], g.abs_dE, s=20, alpha=0.7, color=c31.COLORS.get(c, "0.5"), edgecolors="none", label=c)
    ax.set_xscale("log"); ax.set_yscale("log")
    r = ct[(ct.target == "abs_dE") & (ct.descriptor == d)].iloc[0]
    ax.text(0.04, 0.96, f"pooled $\\rho$ = {r.rho_pooled:.2f}\nwithin $\\rho$ = {r.rho_within:.2f}", transform=ax.transAxes, va="top", fontsize=18)
    ax.set_xlabel(c31.DESC[d], fontsize=22); ax.set_ylabel(r"$|\Delta E|$ per atom (meV)", fontsize=22)
    ax.tick_params(labelsize=17)
    ax.legend(fontsize=13, loc="lower right", markerscale=1.5)
    print("saved", savefig(fig, REV / "figures/descriptors_new_nscf.png", dpi=300, bbox_inches="tight"))


if __name__ == "__main__":
    main()
