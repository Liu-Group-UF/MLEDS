#!/usr/bin/env python
"""Real-space view of a structure's highest-error grid points.

Two panels give the full picture of where the worst grid-point predictions sit:
  * top-down view  (looking down the surface normal z; the x-y plane)
  * cross-section / side view (a lateral axis vs z)

Atoms use jmol element colors; Cu (substrate) is drawn semi-transparent and
adsorbate atoms solid + bold. The top-N highest-error grid points are colored by
log10|error| (shared colorbar). Standalone + heavily parameterized so the figure
can be tuned independently of the UMAP plot.

Example:
    python py-scripts/plot_config_grid_errors.py \
        --val-npz evaluation_results/readout_features_validation/Reaction_45_IS__idx503.npz \
        --top-n 100 --cu-alpha 0.3 --side yz
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plot_style  # noqa: F401  applies house style (Arial, font sizes, NPG colors, vector fonttype)


def load_atoms(path):
    import pickle
    o = pickle.load(open(path, "rb"))
    return o if hasattr(o, "get_positions") else o[0]


def draw_panel(ax, atoms, p, cc, cmap, vmin, vmax, h, v, ads_z, cu_alpha,
               atom_scale, fontsize, label_atoms=None, title=None):
    from ase.data.colors import jmol_colors
    from ase.data import covalent_radii
    pos = atoms.get_positions(); zs = atoms.get_atomic_numbers()
    depth = 3 - h - v
    # atoms back-to-front by the projected-out axis
    for i in np.argsort(pos[:, depth]):
        is_ads = zs[i] in ads_z
        ax.scatter(pos[i, h], pos[i, v],
                   s=(covalent_radii[zs[i]] ** 2) * atom_scale * (1.5 if is_ads else 1.0),
                   c=[jmol_colors[zs[i]]], edgecolors="k",
                   linewidths=(1.3 if is_ads else 0.3),
                   alpha=(1.0 if is_ads else cu_alpha),
                   zorder=(2 if is_ads else 1))
    # probe grid points on top of all atoms
    sc = ax.scatter(p[:, h], p[:, v], c=cc, cmap=cmap, vmin=vmin, vmax=vmax,
                    s=30, alpha=0.95, edgecolors="k", linewidths=0.2, zorder=5)
    if label_atoms is not None:                            # label_atoms = list of atom indices to annotate (may be empty)
        import matplotlib.patheffects as pe
        from ase.data import chemical_symbols
        ax.margins(x=0.10, y=0.10); ax.autoscale_view()
        for i in label_atoms:
            is_ads = zs[i] in ads_z
            ax.annotate(chemical_symbols[zs[i]], (pos[i, h], pos[i, v]), xytext=((14, 0) if is_ads else (0, -9)), textcoords="offset points",
                        ha=("left" if is_ads else "center"), va=("center" if is_ads else "top"), fontsize=(fontsize - 8 if is_ads else fontsize - 12),
                        fontweight=("bold" if is_ads else "normal"), color=("k" if is_ads else "#6b4a1f"), zorder=7,
                        path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])
    ax.set_aspect("equal")
    if title:
        ax.set_title(title, fontsize=fontsize, pad=8)
    lab = "xyz"
    ax.set_xlabel(f"{lab[h]} (Å)", fontsize=fontsize)
    ax.set_ylabel(f"{lab[v]} (Å)", fontsize=fontsize)
    ax.tick_params(labelsize=fontsize - 4)
    return sc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val-npz", required=True, help="per-structure .npz (probe_xyz + abs_error)")
    ap.add_argument("--atoms-pkl", default=None, help="atoms .pkl (default: data/mp/<name>_atoms.pkl)")
    ap.add_argument("--top-n", type=int, default=50, help="number of highest-error grid points to show")
    ap.add_argument("--cmap", default="viridis")
    ap.add_argument("--cu-alpha", type=float, default=0.3, help="opacity for Cu/substrate atoms")
    ap.add_argument("--side", default="yz", choices=["xz", "yz"], help="lateral axis for the cross-section panel")
    ap.add_argument("--ads-z", type=int, nargs="*", default=[1, 6, 7, 8], help="adsorbate atomic numbers")
    ap.add_argument("--atom-scale", type=float, default=160.0, help="atom marker size scale")
    ap.add_argument("--fontsize", type=int, default=32, help="axis-label font size")
    ap.add_argument("--label-atoms", action="store_true", help="add a title to each view and label key atoms (O, H, C next to O, top-right Cu) in the cross-section only")
    ap.add_argument("--output-dir", default="evaluation_results/readout_umap")
    args = ap.parse_args()

    d = np.load(args.val_npz, allow_pickle=True)
    name = str(d["filename"]) if "filename" in d else Path(args.val_npz).stem
    probe_xyz = d["probe_xyz"]
    c_all = np.log10(np.clip(d["abs_error"].astype(float), 1e-8, None))
    top = np.argsort(c_all)[-args.top_n:]
    p, cc = probe_xyz[top], c_all[top]
    vmin, vmax = float(cc.min()), float(cc.max())

    ap_path = args.atoms_pkl or f"data/mp/{Path(str(name)).stem}_atoms.pkl"
    atoms = load_atoms(ap_path)
    ads_z = set(args.ads_z)
    print(f"{name}: top {args.top_n} error points; atoms {ap_path} ({len(atoms)})")

    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    stem = Path(str(name)).stem
    side = {"xz": (0, 2), "yz": (1, 2)}[args.side]
    # one standalone figure per view (no title, no colorbar -> ready to inset)
    panels = [
        ("topview", (0, 1), "Top view"),
        (f"crosssection_{args.side}", side, f"Cross-section ({args.side[0]}\u2013{args.side[1]})"),
    ]
    def pick_labels(h, v):
        """cross-section only: the O, the H, the C directly next to the O, and the right-most Cu of the top Cu layer"""
        zs_, pos_ = atoms.get_atomic_numbers(), atoms.get_positions(); idx = []
        iO = [i for i in range(len(atoms)) if zs_[i] == 8]; idx += iO
        idx += [i for i in range(len(atoms)) if zs_[i] == 1]
        if iO:
            iC = [i for i in range(len(atoms)) if zs_[i] == 6]
            if iC: idx.append(min(iC, key=lambda i: np.linalg.norm(pos_[i] - pos_[iO[0]])))
        cu = [i for i in range(len(atoms)) if zs_[i] == 29]
        if cu:
            ztop = max(pos_[i, 2] for i in cu); top = [i for i in cu if pos_[i, 2] > ztop - 0.8]
            idx.append(max(top, key=lambda i: pos_[i, h]))
        return idx
    for tag, (h, v), title in panels:
        fig, ax = plt.subplots(figsize=(6, 5.5))
        draw_panel(ax, atoms, p, cc, args.cmap, vmin, vmax, h, v, ads_z,
                   args.cu_alpha, args.atom_scale, args.fontsize,
                   label_atoms=((pick_labels(h, v) if tag != 'topview' else []) if args.label_atoms else None),
                   title=(title if args.label_atoms else None))
        op = out / f"config_grid_errors_{stem}_{tag}"
        fig.savefig(f"{op}.png", dpi=200, bbox_inches="tight")
        fig.savefig(f"{op}.pdf", bbox_inches="tight")   # editable vector (fonttype 42)
        fig.savefig(f"{op}.svg", bbox_inches="tight")   # editable vector (text kept as text)
        plt.close(fig)
        print(f"saved {op}.png / .pdf / .svg")


if __name__ == "__main__":
    main()
