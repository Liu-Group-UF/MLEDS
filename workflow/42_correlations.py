#!/usr/bin/env python3
"""Do density-error descriptors track the z-dipole error and the Bader-charge errors?

Structure level (descriptors from 41_descriptors.py, labels = data/mleds, predictions = seed-43 model):
  targets  |d_mu_z| (slabs, 482), signed d_mu_z, Bader per-structure MAE / max |dq| (valence-only and all-electron)
  stats    Spearman pooled, within-category (rank inside each category), eta2 (share of rank variance due to category alone),
           per-category rho for categories with n >= 20
Atom level: |dq| (valence / all-electron) vs local descriptors (local_L1, |local_signed|, rho_sphere, nn_count), pooled and
           within element group.
Writes results/descriptors/{descriptors_per_structure,corr_structure,corr_atoms}.csv + figures/descriptors_new_*.{png,pdf,svg}
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from common import REPO, REV  # noqa: E402

sys.path.insert(0, str(REPO / "py-scripts"))
import plot_style  # noqa: E402,F401
from plot_style import savefig  # noqa: E402

D = REV / "results/descriptors"
E = REV / "results/eval/s43"
DESC = {"nmae_norm_pct": "NMAE", "L2_per_atom": r"$\|\delta\rho\|_2$/atom", "E_H_per_atom_meV": r"$E_H$/atom",
        "E2_HX_per_atom_meV": r"$E_H+E_x^{(2)}$/atom", "s_pred_all": r"$s_\rho$", "s_pred_out": r"$s_\rho$ (no spheres)",
        "planar_abs_err": r"$\int|\Delta\bar\rho(z)|dz$", "planar_L2": r"planar $L_2$", "abs_dN_rel": r"$|\Delta N|/N$",
        "vac_gap_A": "vacuum gap", "slab_thick_A": "slab thickness", "n_atoms": "$N_{atoms}$"}
COLORS = {"CuxO Surface": "#2ecc71", "CuO/Cu Bulk": "#f1c40f", "Cu Coverage": "#8c8c8c", "Reaction": "#9b59b6",
          "Cu+Adsorbate": "#e74c3c", "Cu Metal Surface": "#3498db"}


def within_rank(df, col):
    return df.groupby("category")[col].rank(pct=True)


def eta2(df, col):
    r = df[col].rank()
    tot = ((r - r.mean()) ** 2).sum()
    return float(df.assign(r=r).groupby("category")["r"].agg(lambda s: len(s) * (s.mean() - r.mean()) ** 2).sum() / tot)


def rho(a, b):
    return float(stats.spearmanr(a, b)[0])


def corr_table(df, targets, descs, cats):
    rows = []
    for t in targets:
        for d in descs:
            s = df[[d, t, "category"]].dropna()
            r = {"target": t, "descriptor": d, "n": len(s), "rho_pooled": rho(s[d], s[t]),
                 "rho_within": rho(within_rank(s, d), within_rank(s, t)), "eta2_cat": eta2(s, d)}
            for c in cats:
                x = s[s.category == c]
                r[f"rho_{c}"] = rho(x[d], x[t]) if len(x) >= 20 else np.nan
            rows.append(r)
    return pd.DataFrame(rows).round(3)


def main() -> None:
    desc = pd.concat([pd.read_csv(p) for p in sorted(D.glob("part_*.csv"))], ignore_index=True)
    desc["abs_dN_rel"] = desc["dN_rel"].abs()
    desc.to_csv(D / "descriptors_per_structure.csv", index=False)
    ps = pd.read_csv(E / "per_structure.csv")[["name", "d_mu_z_D"]]
    df = desc.merge(ps, on="name", how="left")
    df["abs_dmu"] = df.d_mu_z_D.abs()
    df["dmu_signed"] = df.d_mu_z_D
    bs = pd.read_csv(REV / "results/bader/per_structure.csv").set_index("name")
    for tag in ("noref", "refm"):      # noref: valence density only;  refm: matched frozen-core (AECCAR0 + valence) reference
        for k_new, k in (("mae_all", "mae"), ("max_all", "max"), ("mae_cu", "mae"), ("mae_ads", "mae")):
            col = f"{k}_{tag}" + {"mae_all": "", "max_all": "", "mae_cu": "_cu", "mae_ads": "_ads"}[k_new]
            df[f"bader_{tag}_{k_new}"] = df.name.map(bs[col])
    print(f"{len(df)} structures; {df.abs_dmu.notna().sum()} with dipole")
    cats = [c for c, n in df.category.value_counts().items() if n >= 20]
    descs = list(DESC)
    tg_dip = ["abs_dmu"]
    tg_bad = [c for c in df.columns if c.startswith("bader_") and c.endswith(("mae_all", "max_all"))]
    ct = corr_table(df, tg_dip + tg_bad, descs, cats)
    ct.to_csv(D / "corr_structure.csv", index=False)
    pd.set_option("display.width", 250)
    for t in tg_dip + tg_bad:
        print(f"\n=== target {t} ===")
        print(ct[ct.target == t].drop(columns="target").set_index("descriptor").to_string())
    # signed dipole: error sign vs descriptors that carry sign
    sg = df.dropna(subset=["dmu_signed"])
    print("\nsigned d_mu_z vs descriptors (Spearman pooled / within):")
    for d in ("dN_rel", "planar_abs_err", "vac_gap_A", "slab_thick_A"):
        print(f"  {d:16s} {rho(sg[d], sg.dmu_signed):+.3f} / {rho(within_rank(sg, d), within_rank(sg, 'dmu_signed')):+.3f}")

    # ---------- atom level
    at = pd.concat([pd.read_csv(p) for p in sorted(D.glob("atoms_part_*.csv"))], ignore_index=True)
    bq = pd.read_csv(REV / "results/bader/per_atom.csv")
    bq["group"] = bq.element
    arows = []
    at["abs_local_signed"] = at.local_signed.abs()
    for ref in ("refm", "noref"):
        m = at.merge(bq[["name", "atom", "group"]].assign(abs_dq=bq[f"dq_{ref}"].abs()), on=["name", "atom"])
        for g, s in [("all", m)] + list(m.groupby("group")):
            if len(s) < 50:
                continue
            for d in ("local_L1", "abs_local_signed", "rho_sphere", "nn_count"):
                arows.append(dict(reference=ref, group=g, descriptor=d, n=len(s), rho=rho(s[d], s.abs_dq)))
    ac = pd.DataFrame(arows).round(3)
    ac.to_csv(D / "corr_atoms.csv", index=False)
    print("\n=== atom level: Spearman(|dq|, local descriptor) ===")
    print(ac.pivot_table(index=["reference", "group"], columns="descriptor", values="rho").to_string())

    # ---------- figure: heatmap pooled / within
    show = [("abs_dmu", r"$|\Delta\mu_z|$")] + [(t, t.replace("bader_", "").replace("_", " ")) for t in tg_bad]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
    for ax, col, ttl in zip(axes, ("rho_pooled", "rho_within"), ("(a) pooled", "(b) within category")):
        M = np.array([[ct[(ct.target == t) & (ct.descriptor == d)][col].iloc[0] for t, _ in show] for d in descs])
        im = ax.imshow(M, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
        ax.set_xticks(range(len(show)), [s for _, s in show], rotation=60, ha="right", fontsize=11)
        ax.set_yticks(range(len(descs)), [DESC[d] for d in descs], fontsize=12)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9.5)
        ax.set_title(ttl, loc="left", fontsize=17)
    fig.colorbar(im, ax=axes, label="Spearman $\\rho$", shrink=0.8)
    print("saved", savefig(fig, REV / "figures/descriptors_new_heatmap.png", dpi=300, bbox_inches="tight"))

    # ---------- figure: best descriptor scatters
    def best(t):
        s = ct[ct.target == t].copy()
        s = s[~s.descriptor.isin(["n_atoms"])]
        return s.reindex(s.rho_within.abs().sort_values(ascending=False).index).descriptor.iloc[0]
    tg = ["abs_dmu", "bader_refm_max_all" if "bader_refm_max_all" in df else tg_bad[0],
          tg_bad[0] if tg_bad[0] != "bader_refm_max_all" else tg_bad[1]]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))
    for ax, t in zip(axes, tg):
        d = best(t)
        for c, s in df.groupby("category"):
            ax.scatter(s[d], s[t], s=16, alpha=0.7, color=COLORS.get(c, "0.5"), edgecolors="none", label=c)
        ax.set_xscale("log"); ax.set_yscale("log")
        r = ct[(ct.target == t) & (ct.descriptor == d)].iloc[0]
        ax.text(0.03, 0.97, f"pooled $\\rho$={r.rho_pooled:.2f}\nwithin $\\rho$={r.rho_within:.2f}", transform=ax.transAxes,
                va="top", fontsize=13)
        ax.set_xlabel(DESC[d]); ax.set_ylabel(t.replace("bader_", "").replace("_", " ") if t != "abs_dmu" else r"$|\Delta\mu_z|$ (D)")
    axes[0].legend(fontsize=10, loc="lower right", markerscale=1.5)
    fig.tight_layout()
    print("saved", savefig(fig, REV / "figures/descriptors_new_scatter.png", dpi=300, bbox_inches="tight"))


if __name__ == "__main__":
    main()
