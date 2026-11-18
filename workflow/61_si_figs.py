#!/usr/bin/env python3
"""Supporting-information figures (si.pdf) remade for the seed-43 model on data/mleds (centred relabels, split_v2, 511 test structures).

  S1  train + validation split by category     S2  test split by category
  S7  planar-averaged density error and vacuum-level splitting of the worst CuxO slab (needs 26_run_locpot_ml.sh)
  S8  wall-clock time, non-SCF vs ML-initialised SCF (OUTCAR 'Elapsed time')
Writes figures/si/S{n}_*.{png,pdf,svg}.  Usage: python 61_si_figs.py [S1 S2 S7 S8]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REV = Path(__file__).resolve().parent
REPO = REV.parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "py-scripts"))
import plot_style  # noqa: E402
from mleds_utils import structure_type  # noqa: E402
from plot_style import savefig  # noqa: E402

plot_style.apply()
SI = REV / "figures/si"; SI.mkdir(parents=True, exist_ok=True)
V3 = REPO / "data/mleds"
ORDER = ["CuxO Surface", "CuO/Cu Bulk", "Cu Coverage", "Reaction", "Cu+Adsorbate", "Cu Metal Surface"]   # order of the manuscript's S1/S2
VORDER = ["CuO/Cu Bulk", "Cu Metal Surface", "CuxO Surface", "Cu Coverage", "Cu+Adsorbate", "Reaction"]   # violin order (top to bottom)
COLORS = {"CuxO Surface": "#2ecc71", "CuO/Cu Bulk": "#f1c40f", "Cu Coverage": "#8c8c8c", "Reaction": "#9b59b6",
          "Cu+Adsorbate": "#e74c3c", "Cu Metal Surface": "#3498db"}
NAME = {"CuxO Surface": "CuxO Surface", "CuO/Cu Bulk": "CuO/Cu Bulk", "Cu Coverage": r"$n$-CO@Cu", "Cu+Adsorbate": r"C$_x$H$_y$O$_z$@Cu",
        "Reaction": r"H$_2$O + C$_x$H$_y$O$_z$@Cu", "Cu Metal Surface": "Cu Metal Surface"}
# ACS (JPCL) figure practice: Arial/Helvetica, 7-8 pt text at the size the figure is PLACED in the SI.  Figures are drawn on a larger canvas and
# scaled by LaTeX, so every size is the target print size divided by K = placed width / native width (see 60_manuscript_figs.py).
ACS_PT = {"panel": 9, "label": 8, "tick": 7, "note": 7}
K_PLACED = {"S1": 0.693, "S3": 0.578, "S5": 0.40, "S6": 0.604, "S7": 0.675, "S8": 0.565}   # placed width (0.8/0.8/0.88/0.65/0.8/0.8 of 6.5 in) / native width
_K = [1.0]


def sz(kind: str) -> float:
    return ACS_PT[kind] / _K[0]


def use_k(key: str) -> None:
    _K[0] = K_PLACED[key]
    plt.rcParams.update({"font.size": sz("tick"), "axes.labelsize": sz("label"), "axes.titlesize": sz("label"),
                         "xtick.labelsize": sz("tick"), "ytick.labelsize": sz("tick"), "legend.fontsize": sz("note")})


def split_names():
    fl = [l.strip() for l in (V3 / "filelist.txt").read_text().splitlines() if l.strip()]
    sp = json.loads((V3 / "split_v2.json").read_text())
    return {k: [fl[i] for i in v] for k, v in sp.items()}


def bars(names, title, out, ylim):
    use_k("S1")
    cnt = pd.Series([structure_type(n) for n in names]).value_counts().reindex(ORDER).fillna(0).astype(int)
    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.bar(range(len(ORDER)), cnt.values, color=[COLORS[c] for c in ORDER], edgecolor="k", linewidth=1)
    for i, v in enumerate(cnt.values):
        ax.text(i, v + ylim * 0.01, str(v), ha="center", fontsize=sz("note"))
    ax.set_xticks(range(len(ORDER))); ax.set_xticklabels([NAME[c] for c in ORDER], rotation=25, ha="right", fontsize=sz("tick"))
    ax.set_ylabel("Number of structures", fontsize=sz("label")); ax.set_ylim(0, ylim); ax.tick_params(axis="y", labelsize=sz("tick"))
    ax.set_title(title, fontsize=sz("label")); ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True)
    print(out, savefig(fig, SI / out, dpi=300, bbox_inches="tight")[0]); plt.close(fig)
    print(cnt.to_dict(), "total", int(cnt.sum()))


def s1_s2():
    sp = split_names()
    bars(sp["train"] + sp["validation"], "Train+Validation Data Distribution by Structure Type", "S1_train_val_distribution.png", 520)
    bars(sp["test"], "Test Data Distribution by Structure Type", "S2_test_distribution.png", 260)


def s7():
    use_k("S7")
    name = "CuxO_Cu211_2x2xc_43"
    pr = pd.read_csv(REV / f"figures/dipole_profile_{name}.csv")
    z = pr.z_rel_A.to_numpy(); dq = pr.dq_new.to_numpy(); drho = dq / np.gradient(z)       # e per Angstrom
    lines = (REPO / f"dft_gt/{name}/CONTCAR").read_text().splitlines()
    sc = float(lines[1]); cell = np.array([[float(x) for x in lines[i].split()] for i in (2, 3, 4)]) * sc
    area = float(np.linalg.norm(np.cross(cell[0], cell[1])))
    el, cnt = lines[5].split(), [int(x) for x in lines[6].split()]
    off = 8 if lines[7].lower().startswith("s") else 7
    za = np.array([float(l.split()[2]) for l in lines[off + 1: off + 1 + sum(cnt)]]) * cell[2, 2]; sym = np.repeat(el, cnt)
    z0 = za[sym == "Cu"].min()
    dpz = pr.mu_new_D.iloc[-1] / 4.803204                                                 # e*A
    # vacuum-level splitting from the two LOCPOT runs (26_run_locpot_ml.sh): GT and ML density, both non-SCF
    import importlib.util
    spec = importlib.util.spec_from_file_location("pp", REV / "25_planar_potential.py"); pp = importlib.util.module_from_spec(spec); spec.loader.exec_module(pp)
    vl = {}
    for w in ("gt", "ml"):
        run = REV / f"runs/locpot_s43/{name}_{w}"; d = np.load(run / "planar_potential.npz")
        vl[w] = pp.vacuum_levels(d["vbar"], float(d["c"]), d["frac_z"])
    dV = (vl["ml"]["v_upper"] - vl["gt"]["v_upper"]) - (vl["ml"]["v_lower"] - vl["gt"]["v_lower"])
    dV_el = 4 * np.pi * 14.399645 * dpz / area                                           # eV, parallel-plate relation
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.axvspan(za.min() - z0, za.max() - z0, color="#f5e6d8", zorder=0)
    ax.plot(z, drho, color="#e74c3c", lw=2); ax.fill_between(z, 0, drho, where=drho > 0, color="#e74c3c", alpha=0.25); ax.fill_between(z, 0, drho, where=drho < 0, color="#e74c3c", alpha=0.25)
    ax.axhline(0, color="k", lw=0.6); y0 = ax.get_ylim()[0] * 0.15
    for s, c in (("Cu", "#8c5a2b"), ("O", "#39b0d6")):
        m = sym == s; ax.plot(za[m] - z0, np.full(m.sum(), y0), "|", color=c, ms=12, mew=2.2, label=f"{s} atom")
    ax.text(0.985, 0.97, rf"$\Delta p_z$ = {dpz:+.2f} $e\cdot$Å" "\n" rf"$\Rightarrow\ \Delta V_\mathrm{{vac}}$ = {dV*1000:.0f} meV (LOCPOT)" "\n"
            rf"4$\pi k_e\Delta p_z/A$ = {dV_el*1000:.0f} meV", transform=ax.transAxes, ha="right", va="top", fontsize=sz("note"), color="#c0392b")
    ax.legend(loc="upper left", fontsize=sz("note"), frameon=False, ncol=2)
    ax.set_xlim(-5, z.max() if z.max() < 22 else 18.5); ax.set_xlabel(r"Relative $z$ position (Å)", fontsize=sz("label")); ax.set_ylabel(r"$\Delta\rho(z)$ (e/Å)", fontsize=sz("label"))
    ax.tick_params(labelsize=sz("tick")); ax.set_title(f"{name}", fontsize=sz("label"))
    print("S7", savefig(fig, SI / "S7_planar_density_error.png", dpi=300, bbox_inches="tight")[0]); plt.close(fig)
    print(f"S7 {name}: dp_z {dpz:.3f} e*A, A {area:.1f} A^2, dV_vac LOCPOT {dV:.3f} eV, parallel-plate {dV_el:.3f} eV (uppper dPhi {vl['ml']['v_upper']-vl['gt']['v_upper']:+.3f}, lower {vl['ml']['v_lower']-vl['gt']['v_lower']:+.3f})")


def s3():
    use_k("S3")
    import glob
    d = pd.concat([pd.read_csv(f) for f in glob.glob(str(REV / "results/sacd/part_*.csv"))])
    d = d[d.category != "CuO/Cu Bulk"]
    b = pd.concat([pd.read_csv(f) for f in glob.glob(str(REV / "runs/sacd_bulk/*/nmae.csv"))]); b["category"] = "CuO/Cu Bulk"   # regenerated on the GT geometry
    d = pd.concat([d[["name", "category", "nmae_pct"]], b[["name", "category", "nmae_pct"]]]); d.to_csv(SI / "S3_sacd_nmae.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5)); n = len(VORDER)
    parts = ax.violinplot([d.loc[d.category == c, "nmae_pct"] for c in VORDER], positions=[n - i for i in range(n)], vert=False, showmedians=True, showextrema=True, widths=0.8)
    for bd, c in zip(parts["bodies"], VORDER):
        bd.set_facecolor(COLORS[c]); bd.set_alpha(0.65); bd.set_edgecolor("k"); bd.set_linewidth(0.6)
    for k in ("cmedians", "cmins", "cmaxes", "cbars"):
        parts[k].set_color("k"); parts[k].set_linewidth(1.4 if k == "cmedians" else 0.9)
    ax.set_yticks(range(n, 0, -1)); ax.set_yticklabels([NAME[c] for c in VORDER], fontsize=sz("tick"))
    ax.set_xlabel("NMAE (%)", fontsize=sz("label")); ax.set_xlim(0, 19.5); ax.tick_params(axis="x", labelsize=sz("tick")); ax.grid(axis="x", linestyle="--", alpha=0.4)
    print("S3", savefig(fig, SI / "S3_sacd_nmae.png", dpi=300, bbox_inches="tight")[0]); plt.close(fig)
    print(f"S3: {len(d)} structures"); print(d.groupby("category").nmae_pct.agg(["count", "median", "min", "max"]).reindex(VORDER).round(2).to_string())


def _fig_module():
    import importlib.util
    sp = importlib.util.spec_from_file_location("figs38", REV / "60_manuscript_figs.py"); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


def s5():
    use_k("S5")
    from scipy.stats import spearmanr
    m = _fig_module(); df = m.load_all()
    de = pd.read_csv(REV / "results/descriptors/descriptors_per_structure.csv")[["name", "s_pred_all", "E2_HX_per_atom_meV", "planar_abs_err"]]
    df = df.drop(columns=[c for c in ("s_pred_all", "planar_abs_err") if c in df.columns]).merge(de, on="name", how="left")
    bd = pd.read_csv(REV / "results/bader/per_structure.csv")[["name", "mae_refm"]]; df = df.merge(bd, on="name", how="left")
    rows = [("abs_dmu", "Dipole error (D)"), ("mae_refm", "Bader charge MAE (e/atom)"), ("abs_dE", "Energy dev. (meV/atom)"),
            ("force_mae_meV_A", "Force dev. (meV/Å)"), ("wf_err", "Work function error (meV)")]
    cols = [("l1_err", r"$\int|\Delta\rho|\,dV$ ($e$)", True), ("s_pred_all", r"RDG $\langle s\rangle_\rho$", False),
            ("E2_HX_per_atom_meV", r"$E_\mathrm{H}+E_\mathrm{x}^{(2)}$ per atom (meV)", True), ("planar_abs_err", r"$A\int|\Delta\bar\rho(z)|\,dz$ ($e$)", True)]
    use_k("S5")   # re-apply: importing 60_manuscript_figs resets the rc defaults
    fig, axes = plt.subplots(5, 4, figsize=(17, 22), gridspec_kw=dict(hspace=0.62, wspace=0.42)); tab = []
    for i, (y, yl) in enumerate(rows):
        for j, (x, xl, logx) in enumerate(cols):
            ax = axes[i, j]; d = df[[x, y, "category"]].dropna(); d = d[(d[y] > 0) & (d[x] > 0)]
            for c in VORDER:
                g = d[d.category == c]; ax.scatter(g[x], g[y], s=14, color=COLORS[c], edgecolors="white", linewidths=0.3, alpha=0.9, zorder=3)
            r = spearmanr(d[x], d[y])[0]; tab.append((y, x, r, len(d)))
            ax.set_yscale("log")
            if logx: ax.set_xscale("log")
            ax.text(0.04, 0.96, rf"$c_\mathrm{{S}}$ = {r:.2f}" "\n" f"$n$ = {len(d)}", transform=ax.transAxes, va="top", fontsize=sz("note"), bbox=dict(boxstyle="round", fc="white", ec="0.6", alpha=0.9))
            if i == len(rows) - 1: ax.set_xlabel(xl, fontsize=sz("label"))
            else: ax.set_xlabel(xl, fontsize=sz("label"))
            if j == 0: ax.set_ylabel(yl.replace(" (", "\n("), fontsize=sz("label"))
            ax.tick_params(labelsize=sz("tick")); ax.grid(alpha=0.25)
    h = [plt.Line2D([], [], marker="o", ls="", color=COLORS[c], ms=10, label=NAME[c]) for c in ["Reaction", "Cu+Adsorbate", "Cu Coverage", "CuxO Surface", "Cu Metal Surface", "CuO/Cu Bulk"]]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=sz("note"), frameon=False, bbox_to_anchor=(0.5, 0.0))
    print("S5", savefig(fig, SI / "S5_descriptor_correlations.png", dpi=250, bbox_inches="tight")[0]); plt.close(fig)
    t = pd.DataFrame(tab, columns=["property", "descriptor", "spearman", "n"]).pivot(index="property", columns="descriptor", values="spearman").round(2)
    print(t.to_string()); t.to_csv(SI / "S5_spearman.csv")


def s6():
    use_k("S6")
    import importlib.util
    from scipy.ndimage import map_coordinates
    sp = importlib.util.spec_from_file_location("bnd", REV / "33_bader_boundary.py"); B = importlib.util.module_from_spec(sp); sp.loader.exec_module(B)
    ps = pd.read_csv(REV / "results/bader/per_structure.csv"); name = ps.loc[ps.max_refm.idxmax(), "name"]
    ref, cell, gt, new, core = B.load_case(name)
    sym = B.ase_read(str(ref.parent / "POSCAR")).get_chemical_symbols(); C0 = [i for i, x in enumerate(sym) if x == "C"]
    cell, mid, u, v, cA, cB, marks = B.slice_frame(ref, C0)
    L, n = 2.4, 341; s = np.linspace(-L, L, n)
    pts = mid[None, None, :] + s[None, :, None] * u[None, None, :] + s[:, None, None] * v[None, None, :]
    f = ((pts @ np.linalg.inv(cell)) % 1.0) * np.array(gt.shape)
    samp = lambda a: map_coordinates(a, f.reshape(-1, 3).T, order=1, mode="grid-wrap").reshape(n, n)
    diff = samp(new - gt); rho = samp(gt + core)
    use_k("S6")
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    im = ax.imshow(diff, origin="lower", extent=[-L, L, -L, L], cmap="bwr", vmin=-0.10, vmax=0.10, zorder=1)
    cs = ax.contour(s, s, rho, levels=[0.2, 0.5, 1, 2, 4], colors="k", linewidths=0.6, alpha=0.5, zorder=2); ax.clabel(cs, fontsize=sz("note"), fmt="%g")
    ax.axvline(0, color="g", ls="--", lw=1.2, zorder=3); ax.text(0.05, -2.25, "C|C midplane", color="g", fontsize=sz("note"))
    for x, y, perp, lab, col in marks:
        if abs(x) <= L and abs(y) <= L and perp < 0.9:
            ax.scatter([x], [y], c=col, s=90, edgecolors="k", zorder=6); ax.text(x, y + 0.14, lab, ha="center", fontsize=sz("note"), fontweight="bold", zorder=7)
    cb = fig.colorbar(im, ax=ax); cb.set_label(r"$\rho_\mathrm{pred}-\rho_\mathrm{gt}$ [e/Å$^3$]", fontsize=sz("label")); cb.ax.tick_params(labelsize=sz("tick"))
    ax.set_xlabel(r"along C$-$C bond [Å]", fontsize=sz("label")); ax.set_ylabel("toward O [Å]", fontsize=sz("label")); ax.tick_params(labelsize=sz("tick"))
    ax.set_title(f"{name.replace('_', ' ')} (largest single-atom Bader error)", fontsize=sz("label"))
    print("S6", savefig(fig, SI / "S6_density_difference.png", dpi=300, bbox_inches="tight")[0]); plt.close(fig)
    print(f"S6 {name}: |diff| max in plane {np.abs(diff).max():.3f} e/A^3; 99th pct {np.percentile(np.abs(diff), 99):.3f}")


def elapsed(path: Path):
    if not path.exists():
        return np.nan
    with open(path, "rb") as fh:
        fh.seek(0, 2); fh.seek(max(0, fh.tell() - 6000))
        m = re.findall(rb"Elapsed time \(sec\):\s+([\d.]+)", fh.read())
    return float(m[-1]) if m else np.nan


def s8():
    use_k("S8")
    ps = pd.read_csv(REV / "results/nscf/per_structure.csv")[["name", "category"]]
    ps["t_nscf"] = [elapsed(REV / f"runs/ml_nscf_s43/{n}/OUTCAR") for n in ps.name]
    ps["t_scf"] = [elapsed(REV / f"runs/ml_scf_s43_aug/{n}/OUTCAR") for n in ps.name]
    ps.to_csv(SI / "S8_wallclock.csv", index=False)
    ok = ps.dropna(subset=["t_nscf", "t_scf"])
    fig, ax = plt.subplots(figsize=(9, 5.5)); n = len(VORDER); off = 0.2
    for hatch, col, pos0 in ((None, "t_nscf", +off), ("////", "t_scf", -off)):
        data = [np.log10(ok.loc[ok.category == c, col]) for c in VORDER]
        parts = ax.violinplot(data, positions=[n - i + pos0 for i in range(n)], vert=False, showmedians=True, showextrema=True, widths=0.36)
        for b, c in zip(parts["bodies"], VORDER):
            b.set_facecolor(COLORS[c]); b.set_alpha(0.65); b.set_edgecolor("k"); b.set_linewidth(0.6)
            if hatch: b.set_hatch(hatch)
        for k in ("cmedians", "cmins", "cmaxes", "cbars"):
            parts[k].set_color("k"); parts[k].set_linewidth(1.4 if k == "cmedians" else 0.9)
    ax.set_yticks(range(n, 0, -1)); ax.set_yticklabels([NAME[c] for c in VORDER], fontsize=sz("tick"))
    ticks = np.arange(1, 6); ax.set_xticks(ticks); ax.set_xticklabels([rf"$10^{{{t}}}$" for t in ticks], fontsize=sz("tick"))
    ax.set_xlabel("Wall clock time (s)", fontsize=sz("label")); ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(handles=[Patch(facecolor="0.8", edgecolor="k", label="Non-SCF (fixed ML density)"), Patch(facecolor="0.8", edgecolor="k", hatch="////", label="SCF (ML-initialized)")],
              loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2, frameon=False, fontsize=sz("note"))
    print("S8", savefig(fig, SI / "S8_wallclock.png", dpi=300, bbox_inches="tight")[0]); plt.close(fig)
    g = ok.groupby("category").agg(n=("name", "size"), nscf_med=("t_nscf", "median"), scf_med=("t_scf", "median"))
    g["saving_%"] = 100 * (1 - g.nscf_med / g.scf_med)
    ok = ok.assign(sav=100 * (1 - ok.t_nscf / ok.t_scf))
    print(f"S8: {len(ok)} structures with both OUTCARs; per-structure saving median {ok.sav.median():.1f}%, min {ok.sav.min():.1f}%, max {ok.sav.max():.1f}%")
    print(g.reindex(VORDER).round(1).to_string())
    print("per-category median saving of per-structure ratios:", ok.groupby("category").sav.median().round(1).to_dict())


if __name__ == "__main__":
    want = set(sys.argv[1:]) or {"S1", "S2", "S3", "S5", "S6", "S7", "S8"}
    if want & {"S1", "S2"}:
        s1_s2()
    if "S3" in want:
        s3()
    if "S5" in want:
        s5()
    if "S6" in want:
        s6()
    if "S7" in want:
        s7()
    if "S8" in want:
        s8()
