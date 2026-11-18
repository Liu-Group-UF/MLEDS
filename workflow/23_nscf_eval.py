#!/usr/bin/env python3
"""Non-SCF evaluation of the seed-43 model (seed 43): energies, forces, and chemical properties derived from them.

Inputs : runs/ml_nscf_s43/NAME/{RESULT.txt,OUTCAR,forces.dat}  (ML density + GT PAW occupancies, ICHARG=11)
         reference = dft_gt/NAME (relabelled slabs), cold-start SCF with the same INCAR.
Outputs: results/nscf/{per_structure,reaction,workfunction,stability}.csv, summary.txt
         figures/nscf_new_energy_force.{png,pdf,svg}, figures/nscf_new_chemical.{png,pdf,svg}
Chemical properties
  reaction energy dE_rxn = E(FS) - E(IS) and barrier E_a = E(TS) - E(IS) for the 9 Reaction_N triplets
  work function Phi = V_vac - E_F on the two sides of the 223 CuxO slabs
  relative stability of configurations with identical composition (rank correlation and error in E_i - <E>)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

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

RUNS = REV / "runs/ml_nscf_s43"
OUT = REV / "results/nscf"
OUT.mkdir(parents=True, exist_ok=True)
COLORS = {"CuxO Surface": "#2ecc71", "CuO/Cu Bulk": "#f1c40f", "Cu Coverage": "#8c8c8c", "Reaction": "#9b59b6",
          "Cu+Adsorbate": "#e74c3c", "Cu Metal Surface": "#3498db"}


TICK = {"CuxO Surface": "CuxO\nSurface", "CuO/Cu Bulk": "CuO/Cu\nBulk", "Cu Coverage": "Cu\nCoverage", "Reaction": "Reaction",
        "Cu+Adsorbate": "Cu+\nAdsorbate", "Cu Metal Surface": "Cu Metal\nSurface"}


def last_block(path: Path, key: bytes, nlines: int, skip: int = 0):
    b = path.read_bytes()
    i = b.rfind(key)
    if i < 0:
        return None
    return b[i:].decode(errors="ignore").splitlines()[skip:skip + nlines]


def forces_from_outcar(path: Path, n: int) -> np.ndarray:
    L = last_block(path, b"TOTAL-FORCE", n + 3)
    return np.array([[float(x) for x in l.split()[3:6]] for l in L[2:2 + n]])


def efermi(path: Path) -> float:
    b = path.read_bytes()
    i = b.rfind(b"E-fermi")
    return float(re.search(r"E-fermi\s*:\s*(-?[\d.]+)", b[i:i + 200].decode()).group(1))


def vac(path: Path):
    b = path.read_bytes()
    i = b.rfind(b"vacuum level on the upper side")
    if i < 0:
        return (np.nan, np.nan)
    v = b[i:i + 200].decode().splitlines()[0].split()[-2:]
    return float(v[0]), float(v[1])


def composition(poscar: Path) -> str:
    L = poscar.read_text().splitlines()
    return "".join(f"{e}{c}" for e, c in zip(L[5].split(), L[6].split()))


def gather() -> pd.DataFrame:
    base = pd.read_csv(REV / "results/eval/s43/per_structure.csv")[["name", "category", "n_atoms"]]
    rows = []
    for _, r in base.iterrows():
        n = r["name"]
        d = RUNS / n
        gt = REPO / "dft_gt" / n
        if not gt.is_dir():
            gt = REPO / "dft_gt" / n
        if not (d / "RESULT.txt").exists():
            continue
        res = dict(l.split(None, 1) for l in (d / "RESULT.txt").read_text().splitlines() if l.strip())
        em, eg = float(res["E_ml"]), float(res["E_gt"])
        row = dict(name=n, category=r["category"], n_atoms=int(r["n_atoms"]), E_ml=em, E_gt=eg,
                   dE=em - eg, dE_per_atom_meV=(em - eg) / r["n_atoms"] * 1e3, comp=composition(d / "POSCAR"))
        try:
            fm = np.loadtxt(d / "forces.dat")[:, 3:6]
            fg = forces_from_outcar(gt / "OUTCAR", int(r["n_atoms"]))
            row["force_mae_meV_A"] = float(np.abs(fm - fg).mean() * 1e3)
            row["force_max_meV_A"] = float(np.abs(fm - fg).max() * 1e3)
            row["force_rmse_meV_A"] = float(np.sqrt(((fm - fg) ** 2).mean()) * 1e3)
        except Exception as e:  # noqa: BLE001
            print("force fail", n, e, flush=True)
        try:
            vm, vg = vac(d / "OUTCAR"), vac(gt / "OUTCAR")
            fm_, fg_ = efermi(d / "OUTCAR"), efermi(gt / "OUTCAR")
            row.update(wf_up_ml=vm[0] - fm_, wf_lo_ml=vm[1] - fm_, wf_up_gt=vg[0] - fg_, wf_lo_gt=vg[1] - fg_)
        except Exception as e:  # noqa: BLE001
            print("wf fail", n, e, flush=True)
        rows.append(row)
        print(n, f"{row['dE_per_atom_meV']:.1f} meV/atom", flush=True)
    return pd.DataFrame(rows)


def reaction_table(df: pd.DataFrame) -> pd.DataFrame:
    e = df.set_index("name")
    rows = []
    for k in sorted({m.group(1) for n in e.index if (m := re.match(r"Reaction_(\d+)_(IS|TS|FS)$", n))}, key=int):
        ids = [f"Reaction_{k}_{s}" for s in ("IS", "TS", "FS")]
        if not all(i in e.index for i in ids):
            continue
        a, t, f = (e.loc[i] for i in ids)
        rows.append(dict(reaction=int(k), dErxn_gt=f.E_gt - a.E_gt, dErxn_ml=f.E_ml - a.E_ml,
                         Ea_gt=t.E_gt - a.E_gt, Ea_ml=t.E_ml - a.E_ml))
    r = pd.DataFrame(rows)
    r["err_rxn_meV"] = (r.dErxn_ml - r.dErxn_gt) * 1e3
    r["err_Ea_meV"] = (r.Ea_ml - r.Ea_gt) * 1e3
    return r


def stability_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for comp, g in df.groupby("comp"):
        if len(g) < 3:
            continue
        g = g.assign(rel_gt=g.E_gt - g.E_gt.mean(), rel_ml=g.E_ml - g.E_ml.mean())
        rho = stats.spearmanr(g.E_gt, g.E_ml)[0]
        tau = stats.kendalltau(g.E_gt, g.E_ml)[0]
        for _, x in g.iterrows():
            rows.append(dict(comp=comp, name=x["name"], category=x["category"], n_group=len(g), rel_gt=x.rel_gt, rel_ml=x.rel_ml,
                             spearman_group=rho, kendall_group=tau, same_lowest=bool(g.E_gt.idxmin() == g.E_ml.idxmin())))
    return pd.DataFrame(rows)


def main() -> None:
    df = gather()
    df.to_csv(OUT / "per_structure.csv", index=False)
    print(len(df), "structures with nscf results")
    r = reaction_table(df)
    r.to_csv(OUT / "reaction.csv", index=False)
    wf = df[df.category == "CuxO Surface"].dropna(subset=["wf_up_ml"]).copy()
    wf["err_up"] = wf.wf_up_ml - wf.wf_up_gt
    wf["err_lo"] = wf.wf_lo_ml - wf.wf_lo_gt
    wf.to_csv(OUT / "workfunction.csv", index=False)
    st = stability_table(df)
    st.to_csv(OUT / "stability.csv", index=False)

    L = []
    L.append(f"n = {len(df)}   E_ml - E_gt: median |dE|/atom {df.dE_per_atom_meV.abs().median():.1f} meV; mean {df.dE_per_atom_meV.abs().mean():.1f}")
    L.append("by category: median |dE|/atom (meV), median force MAE (meV/A), n")
    g = df.groupby("category").agg(n=("name", "size"), dE=("dE_per_atom_meV", lambda s: s.abs().median()),
                                   F=("force_mae_meV_A", "median"), dE_signed=("dE_per_atom_meV", "median"))
    L.append(g.round(1).to_string())
    L.append(f"\nREACTIONS (n={len(r)}): MAE reaction energy {r.err_rxn_meV.abs().mean():.1f} meV, max {r.err_rxn_meV.abs().max():.1f}; "
             f"MAE barrier {r.err_Ea_meV.abs().mean():.1f} meV, max {r.err_Ea_meV.abs().max():.1f}; "
             f"median |err| {r.err_rxn_meV.abs().median():.0f} (dE_rxn) / {r.err_Ea_meV.abs().median():.0f} meV (Ea)")
    L.append(f"  dErxn range (GT) {r.dErxn_gt.min():.2f}..{r.dErxn_gt.max():.2f} eV; Ea range {r.Ea_gt.min():.2f}..{r.Ea_gt.max():.2f} eV")
    L.append(f"  Pearson r: dErxn {np.corrcoef(r.dErxn_gt, r.dErxn_ml)[0, 1]:.4f}, Ea {np.corrcoef(r.Ea_gt, r.Ea_ml)[0, 1]:.4f}")
    L.append(f"\nWORK FUNCTION CuxO (n={len(wf)}): MAE per side {np.r_[wf.err_up.abs(), wf.err_lo.abs()].mean() * 1e3:.0f} meV; "
             f"median {np.median(np.r_[wf.err_up.abs(), wf.err_lo.abs()]) * 1e3:.0f} meV; "
             f"difference-of-sides MAE {(wf.err_up - wf.err_lo).abs().mean() * 1e3:.0f} meV")
    if len(st):
        gg = st.drop_duplicates("comp")
        L.append(f"\nSTABILITY ranking, {len(gg)} compositions with >=3 configurations ({len(st)} structures): "
                 f"median Spearman {gg.spearman_group.median():.2f}, mean {gg.spearman_group.mean():.2f}; "
                 f"lowest-energy structure identified in {gg.same_lowest.mean() * 100:.0f}% of groups; "
                 f"MAE of E_i-<E> {(st.rel_ml - st.rel_gt).abs().mean() * 1e3:.0f} meV")
        gc = st.assign(err=(st.rel_ml - st.rel_gt).abs() * 1e3).groupby("category").agg(n=("name", "size"), MAE_meV=("err", "mean"))
        L.append(gc.round(1).to_string())
    (OUT / "summary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    # ---- figure 1: energy and force error by category
    cats = [c for c in COLORS if c in set(df.category)]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    for ax, col, lab in ((axes[0], "dE_per_atom_meV", r"$|\Delta E|$ per atom (meV)"), (axes[1], "force_mae_meV_A", r"Force MAE (meV/$\mathrm{\AA}$)")):
        for i, c in enumerate(cats):
            v = df[df.category == c][col].abs().dropna()
            ax.scatter(i + rng.uniform(-0.25, 0.25, len(v)), v, s=22, alpha=0.6, color=COLORS[c], edgecolors="none")
            ax.hlines(v.median(), i - 0.35, i + 0.35, color="k", lw=2.5)
        ax.set_yscale("log")
        ax.set_xticks(range(len(cats)), [TICK.get(c, c) for c in cats], fontsize=14)
        ax.set_ylabel(lab, fontsize=22)
        ax.tick_params(axis="y", labelsize=18)
    fig.tight_layout()
    print("saved", savefig(fig, REV / "figures/nscf_new_energy_force.png", dpi=300, bbox_inches="tight"))

    # ---- figure 2: chemical properties
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.4))
    ax = axes[0]
    ax.scatter(r.dErxn_gt, r.dErxn_ml, s=120, color="#9b59b6", label=r"$\Delta E_{rxn}$", edgecolors="k", lw=0.5)
    ax.scatter(r.Ea_gt, r.Ea_ml, s=120, marker="^", color="#e67e22", label=r"$E_a$", edgecolors="k", lw=0.5)
    lo = min(r.dErxn_gt.min(), r.Ea_gt.min(), r.dErxn_ml.min()) - 0.1
    hi = max(r.dErxn_gt.max(), r.Ea_gt.max(), r.Ea_ml.max()) + 0.1
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("DFT (eV)", fontsize=22); ax.set_ylabel("ML density, non-SCF (eV)", fontsize=22)
    ax.text(0.04, 0.96, f"MAE: {r.err_rxn_meV.abs().mean():.0f} meV ($\\Delta E_{{rxn}}$)\n{r.err_Ea_meV.abs().mean():.0f} meV ($E_a$)",
            transform=ax.transAxes, va="top", fontsize=17)
    ax.legend(fontsize=17, loc="lower right"); ax.tick_params(labelsize=18)
    ax = axes[1]
    for side, mk in (("up", "o"), ("lo", "s")):
        ax.scatter(wf[f"wf_{side}_gt"], wf[f"wf_{side}_ml"], s=26, alpha=0.6, marker=mk, color="#2ecc71", edgecolors="none")
    allv = np.r_[wf.wf_up_gt, wf.wf_lo_gt, wf.wf_up_ml, wf.wf_lo_ml]
    ax.plot([allv.min(), allv.max()], [allv.min(), allv.max()], "k--", lw=1)
    ax.set_xlabel("DFT work function (eV)", fontsize=22); ax.set_ylabel("ML density, non-SCF (eV)", fontsize=22)
    m = np.r_[wf.err_up.abs(), wf.err_lo.abs()].mean() * 1e3
    ax.text(0.04, 0.96, f"MAE {m:.0f} meV\n$n$ = {len(wf)} slabs, 2 sides", transform=ax.transAxes, va="top", fontsize=17)
    ax.tick_params(labelsize=18)
    ax = axes[2]
    if len(st):
        for c, s in st.groupby("category"):
            ax.scatter(s.rel_gt, s.rel_ml, s=18, alpha=0.6, color=COLORS.get(c, "0.5"), edgecolors="none", label=c)
        v = np.r_[st.rel_gt, st.rel_ml]
        ax.plot([v.min(), v.max()], [v.min(), v.max()], "k--", lw=1)
        gg = st.drop_duplicates("comp")
        ax.text(0.04, 0.96, f"median Spearman {gg.spearman_group.median():.2f}\n{len(gg)} compositions", transform=ax.transAxes, va="top", fontsize=17)
    ax.set_xlabel(r"DFT $E_i-\langle E\rangle$ (eV)", fontsize=22); ax.set_ylabel("ML density, non-SCF (eV)", fontsize=22)
    ax.tick_params(labelsize=18)
    fig.tight_layout()
    print("saved", savefig(fig, REV / "figures/nscf_new_chemical.png", dpi=300, bbox_inches="tight"))


if __name__ == "__main__":
    main()
