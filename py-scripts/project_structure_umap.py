#!/usr/bin/env python
"""Project one structure's grid-point readout features onto the training UMAP.

The training UMAP reducer is fit once and cached (the original run only saved
coordinates, not the reducer, so new points couldn't be transformed). Then a
single structure's grid points are transformed through that same reducer and
overlaid on the training kernel-density background:

  * training density  -> gray contour lines (no colorbar)
  * structure points  -> colored by per-grid-point prediction |error| (colorbar)

Axes are labelled UMAP 1 / UMAP 2 and cropped to the dense-region window.

Usage:
  # 1) build the reducer cache (once; CPU job, multithreaded)
  python py-scripts/project_structure_umap.py --fit-only

  # 2) overlay a structure (fast; loads the cache)
  python py-scripts/project_structure_umap.py \
      --val-npz evaluation_results/readout_features_validation/Reaction_45_IS__idx503.npz
"""
import argparse
import glob
import os
import re
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS",
                      os.environ.get("SLURM_CPUS_PER_TASK", str(os.cpu_count() or 1)))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plot_style  # noqa: F401  applies house style (Arial, font sizes, NPG colors, vector fonttype)
import matplotlib.lines as mlines
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3d projection)
from scipy.stats import gaussian_kde
from scipy import ndimage
import joblib


def load_atoms(path):
    import pickle
    obj = pickle.load(open(path, "rb"))
    return obj if hasattr(obj, "get_positions") else obj[0]


def add_config_inset_3d(fig, atoms, probe_xyz, c, cmap, vmin, vmax,
                        rect=(0.0, 0.0, 0.44, 0.44), elev=18, azim=-72, zpad=2.0,
                        top_n=100, ads_z=(1, 6, 7, 8)):
    """3D inset: structure + the top_n highest-error grid points.

    Cu (substrate) atoms are drawn transparent; adsorbate atoms solid and bold.
    Grid points use one constant size, colored by error (shared scale).
    """
    from ase.data.colors import jmol_colors
    from ase.data import covalent_radii

    axin = fig.add_axes(rect, projection="3d")
    pos = atoms.get_positions(); zs = atoms.get_atomic_numbers()

    # the top_n highest-error grid points only
    top = np.argsort(c)[-top_n:]
    p, cc = probe_xyz[top], c[top]

    # substrate (Cu) transparent, drawn first
    sub = ~np.isin(zs, ads_z)
    axin.scatter(pos[sub, 0], pos[sub, 1], pos[sub, 2], c=jmol_colors[zs[sub]],
                 s=(covalent_radii[zs[sub]] ** 2) * 70, edgecolors="none",
                 alpha=0.15, depthshade=False)
    # top-error grid points, constant size, shared color scale
    axin.scatter(p[:, 0], p[:, 1], p[:, 2], c=cc, cmap=cmap, vmin=vmin, vmax=vmax,
                 s=22, alpha=0.9, linewidths=0, depthshade=False)
    # adsorbate atoms solid and bold, on top
    ads = np.isin(zs, ads_z)
    axin.scatter(pos[ads, 0], pos[ads, 1], pos[ads, 2], c=jmol_colors[zs[ads]],
                 s=(covalent_radii[zs[ads]] ** 2) * 160, edgecolors="k", linewidths=1.2,
                 alpha=1.0, depthshade=False)

    zmin, zmax = pos[:, 2].min() - zpad, pos[:, 2].max() + zpad
    cell = np.array(atoms.get_cell())
    try:
        axin.set_box_aspect((cell[0, 0], cell[1, 1], zmax - zmin))
    except Exception:
        pass
    axin.set_zlim(zmin, zmax)
    axin.view_init(elev=elev, azim=azim)
    axin.set_axis_off()   # no lattice/axis frame
    axin.set_title(f"real-space config (top {top_n} error pts)", fontsize=6.5, pad=0)


def stratified_error_indices(abs_err, k, rng, n_bins=10):
    order = np.argsort(abs_err)
    bins = np.array_split(order, n_bins)
    per = max(1, k // n_bins)
    return np.concatenate([rng.choice(b, size=min(per, len(b)), replace=False) for b in bins if len(b)])


# 0e (even-scalar) channels are the only part of the final-layer probe feature the
# density readout (o3.Linear -> "0e") actually consumes; "scalars" also carries 0o
# and "invariants" also carries l>0 norms. Selecting 0e isolates the true
# density-determining latent. feature_names is aligned to the `invariants` array.
_RE_0E = re.compile(r"^l0p1_\d+$")


def get_features(d, feature_set):
    if feature_set != "scalars_0e":
        return np.asarray(d[feature_set])
    names = [str(n) for n in d["feature_names"]]
    cols = [i for i, n in enumerate(names) if _RE_0E.match(n)]
    if not cols:
        raise SystemExit("no 0e (l0p1_*) channels found in feature_names")
    return np.asarray(d["invariants"])[:, cols]


def load_train(train_dir, feature_set, max_points, seed):
    files = sorted(glob.glob(str(Path(train_dir) / "*.npz")))
    X, ae = [], []
    for f in files:
        z = np.load(f, allow_pickle=True)
        X.append(get_features(z, feature_set)); ae.append(z["abs_error"])
    X = np.concatenate(X); ae = np.concatenate(ae)
    rng = np.random.default_rng(seed)
    if X.shape[0] > max_points:
        sel = stratified_error_indices(ae, max_points, rng)
        X = X[sel]
    print(f"training: {X.shape[0]:,} points x {X.shape[1]} dims (from {len(files)} structures)")
    return X


def high_density_window(emb, bins=220, min_count=2, pad=0.05):
    H, xe, ye = np.histogram2d(emb[:, 0], emb[:, 1], bins=bins)
    lbl, n = ndimage.label(H >= min_count)
    if n == 0:
        return (emb[:, 0].min(), emb[:, 0].max()), (emb[:, 1].min(), emb[:, 1].max())
    sums = ndimage.sum(H, lbl, index=range(1, n + 1))
    ix, iy = np.where(lbl == int(np.argmax(sums)) + 1)
    xc, yc = 0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:])
    x0, x1, y0, y1 = xc[ix].min(), xc[ix].max(), yc[iy].min(), yc[iy].max()
    px, py = pad * (x1 - x0), pad * (y1 - y0)
    return (x0 - px, x1 + px), (y0 - py, y1 + py)


def build_cache(args):
    from sklearn.preprocessing import StandardScaler
    import umap
    X = load_train(args.train_dir, args.feature_set, args.max_points, args.seed)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    multithread = args.n_jobs != 1
    print(f"fitting UMAP (n_jobs={args.n_jobs}, NUMBA_NUM_THREADS={os.environ.get('NUMBA_NUM_THREADS')})...")
    reducer = umap.UMAP(n_neighbors=args.n_neighbors, min_dist=args.min_dist,
                        random_state=None if multithread else args.seed,
                        n_jobs=args.n_jobs, metric="euclidean")
    train_emb = reducer.fit_transform(Xs)
    xlim, ylim = high_density_window(train_emb)
    joblib.dump({"scaler": scaler, "reducer": reducer}, args.cache)
    np.savez_compressed(str(args.cache) + ".emb.npz",
                        train_emb=train_emb, xlim=xlim, ylim=ylim)
    print(f"cached reducer -> {args.cache}; window x={xlim} y={ylim}")
    return scaler, reducer, train_emb, xlim, ylim


def load_cache(args):
    obj = joblib.load(args.cache)
    e = np.load(str(args.cache) + ".emb.npz")
    return obj["scaler"], obj["reducer"], e["train_emb"], tuple(e["xlim"]), tuple(e["ylim"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-dir", default="evaluation_results/readout_features_train")
    ap.add_argument("--val-npz", default=None, help="per-structure .npz to overlay")
    ap.add_argument("--cache", default="evaluation_results/readout_umap/umap_reducer_0e.joblib")
    ap.add_argument("--feature-set", default="scalars_0e")
    ap.add_argument("--max-points", type=int, default=200000)
    ap.add_argument("--n-neighbors", type=int, default=30)
    ap.add_argument("--min-dist", type=float, default=0.1)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fit-only", action="store_true")
    ap.add_argument("--output-dir", default="evaluation_results/readout_umap")
    ap.add_argument("--cmap", default="viridis")
    ap.add_argument("--min-log-error", type=float, default=None,
                    help="only plot grid points with log10(|error|) >= this value")
    ap.add_argument("--top-n", type=int, default=50,
                    help="only plot the N highest-error grid points (matches the config view colorbar)")
    ap.add_argument("--no-title", action="store_true", help="omit the plot title")
    ap.add_argument("--atoms-pkl", default=None,
                    help="atoms .pkl for the real-space inset (default: data/mp/<name>_atoms.pkl)")
    ap.add_argument("--inset", action="store_true",
                    help="draw the real-space config inset (off by default; see plot_config_grid_errors.py)")
    ap.add_argument("--y-pad", type=float, default=0.0,
                    help="fractional padding added to both top and bottom of the y-axis window (e.g. 0.25 adds 25%% each side, to de-crowd the plot)")
    ap.add_argument("--y-pad-top", type=float, default=None,
                    help="fractional padding added to just the top of the y-axis window (overrides --y-pad for the top side)")
    ap.add_argument("--y-pad-bottom", type=float, default=None,
                    help="fractional padding added to just the bottom of the y-axis window (overrides --y-pad for the bottom side)")
    args = ap.parse_args()
    args.cache = Path(args.cache)
    args.cache.parent.mkdir(parents=True, exist_ok=True)

    if args.cache.exists() and Path(str(args.cache) + ".emb.npz").exists():
        print(f"loading cached reducer from {args.cache}")
        scaler, reducer, train_emb, xlim, ylim = load_cache(args)
    else:
        scaler, reducer, train_emb, xlim, ylim = build_cache(args)

    if args.y_pad or args.y_pad_top is not None or args.y_pad_bottom is not None:
        y0, y1 = ylim
        span = y1 - y0
        pad_top = args.y_pad_top if args.y_pad_top is not None else args.y_pad
        pad_bottom = args.y_pad_bottom if args.y_pad_bottom is not None else args.y_pad
        ylim = (y0 - pad_bottom * span, y1 + pad_top * span)

    if args.fit_only:
        print("fit-only: done.")
        return
    if not args.val_npz:
        raise SystemExit("provide --val-npz to overlay a structure (or use --fit-only)")

    v = np.load(args.val_npz, allow_pickle=True)
    name = str(v["filename"]) if "filename" in v else Path(args.val_npz).stem
    Xv = scaler.transform(get_features(v, args.feature_set))
    val_emb = reducer.transform(Xv)
    err = v["abs_error"].astype(float)
    print(f"overlay {name}: {val_emb.shape[0]:,} grid points, NMAE={float(v['structure_nmae']):.3f}%")

    # KDE background (training) within window -> gray contour lines, no colorbar
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    inwin = ((train_emb[:, 0] >= xlim[0]) & (train_emb[:, 0] <= xlim[1]) &
             (train_emb[:, 1] >= ylim[0]) & (train_emb[:, 1] <= ylim[1]))
    rng = np.random.default_rng(args.seed)
    sub = train_emb[inwin][rng.choice(inwin.sum(), min(15000, inwin.sum()), replace=False)]
    kde = gaussian_kde(sub.T)
    gx, gy = np.mgrid[xlim[0]:xlim[1]:200j, ylim[0]:ylim[1]:200j]
    zz = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)

    fig, ax = plt.subplots(figsize=(7.6, 6))
    # training distribution as gray filled density (where most data lie) + contour lines
    ax.contourf(gx, gy, zz, levels=12, cmap="Greys", alpha=0.55, zorder=0)
    ax.contour(gx, gy, zz, levels=10, colors="0.45", linewidths=0.6, zorder=1)

    c = np.log10(np.clip(err, 1e-8, None))
    e = val_emb
    px = v["probe_xyz"]
    if args.top_n is not None:
        idx = np.argsort(c)[-args.top_n:]
        print(f"  showing top {args.top_n} highest-error points (log10|error| in [{c[idx].min():.2f}, {c[idx].max():.2f}])")
        e, c, px = e[idx], c[idx], px[idx]
    elif args.min_log_error is not None:
        keep = c >= args.min_log_error
        print(f"  showing {keep.sum():,}/{len(c):,} points with log10|error| >= {args.min_log_error}")
        e, c, px = e[keep], c[keep], px[keep]
    vmin, vmax = float(c.min()), float(c.max())
    order = np.argsort(c)                 # draw worst on top
    sc = ax.scatter(e[order, 0], e[order, 1], c=c[order], s=32, cmap=args.cmap,
                    vmin=vmin, vmax=vmax, linewidths=0, zorder=2)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("log10(|error|)", fontsize=14)   # Fig 2b is placed at ~0.57x: 14 pt -> 8 pt in print (ACS)
    cb.ax.tick_params(labelsize=12)

    # legend for the training KDE (gray)
    kde_proxy = mlines.Line2D([], [], color="0.5", marker="s", linestyle="none",
                              markersize=9, alpha=0.7, label="KDE density for training data")
    ax.legend(handles=[kde_proxy], loc="upper right", fontsize=12, frameon=False)

    if not args.no_title:
        ax.set_title(f"{name}  (NMAE {float(v['structure_nmae']):.2f}%) on training UMAP density")
    ax.set_xlabel("UMAP 1", fontsize=14); ax.set_ylabel("UMAP 2", fontsize=14)
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_xticks([]); ax.set_yticks([])

    # real-space configuration inset with the same colored grid points
    if args.inset:
        ap_path = args.atoms_pkl or f"data/mp/{Path(str(name)).stem}_atoms.pkl"
        if Path(ap_path).exists():
            atoms = load_atoms(ap_path)
            add_config_inset_3d(fig, atoms, px, c, args.cmap, vmin, vmax, top_n=args.top_n)
            print(f"  3D inset: {ap_path} ({len(atoms)} atoms)")
        else:
            print(f"  WARNING: atoms pkl not found ({ap_path}); skipping inset")

    fig.tight_layout()
    suffix = (f"_top{args.top_n}" if args.top_n is not None
              else f"_minlog{args.min_log_error}" if args.min_log_error is not None
              else "")
    stem = out / f"project_{Path(str(name)).stem}{suffix}"
    fig.savefig(f"{stem}.png", dpi=200)
    fig.savefig(f"{stem}.pdf")   # editable vector (fonttype 42)
    fig.savefig(f"{stem}.svg")   # editable vector (text kept as text)
    plt.close(fig)
    print(f"saved {stem}.png / .pdf / .svg")


if __name__ == "__main__":
    main()
