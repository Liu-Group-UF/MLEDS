#!/usr/bin/env python
"""Grid-point prediction error as a function of local UMAP density.

Companion to plot_umap_zoom_density.py: instead of visualizing the 2-D kernel
density itself, this asks whether points that sit in DENSE regions of the
readout-feature UMAP (common, well-represented local environments) have lower
prediction error than points in SPARSE regions (rare/out-of-distribution
environments).

  1. use every point in the embedding by default (all 1,000,000 for the
     `embedding_all_*` file) -- evaluating a KDE fit on a small subsample
     against the full point set is cheap (the fit-sample size, not the
     eval-sample size, dominates cost), so no subsampling is needed here,
  2. fit a Gaussian KDE on a subsample of the UMAP (x, y) coordinates (fitting
     cost is the bottleneck), then evaluate it at every point to get a
     per-point local UMAP density,
  3. fit a SECOND Gaussian KDE on (log10 density, log10 |error|) -- again on a
     subsample for the fit -- and evaluate it over a fine grid to render a
     smooth contour of the joint distribution. This scales to any point count
     because the contour is a fixed-size grid, not one mark per point.

Reads the embedding written by run_umap_readout.py. Use the `embedding_all_*`
variant (from --transform-all) as input for the broadest point count.

Example (all points in the embedding file):
    python py-scripts/plot_umap_density_vs_error.py \
        --embedding evaluation_results/readout_umap/embedding_all_umap_invariants.npz \
        --output-dir evaluation_results/readout_umap

Example (restrict to a subsample for a quick check):
    python py-scripts/plot_umap_density_vs_error.py \
        --embedding evaluation_results/readout_umap/embedding_all_umap_invariants.npz \
        --output-dir evaluation_results/readout_umap \
        --sample-frac 0.2 --kde-fit-sample 10000
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plot_style  # noqa: F401  applies house style (Arial, font sizes, NPG colors, vector fonttype)
from scipy.stats import gaussian_kde, spearmanr


def subsample(emb, err, n, rng):
    """Randomly subsample n (embedding, error) pairs; identity if n <= 0 or n >= len."""
    N = emb.shape[0]
    if n <= 0 or n >= N:
        return emb, err
    sel = rng.choice(N, size=n, replace=False)
    return emb[sel], err[sel]


def fit_kde(points, fit_n, rng):
    """Fit a Gaussian KDE on a (further) subsample of points; fitting cost
    dominates, so this subsample is kept separate from -- and typically
    smaller than -- the set the density is later evaluated on."""
    fit_pts = points[rng.choice(points.shape[0], min(fit_n, points.shape[0]), replace=False)]
    return gaussian_kde(fit_pts.T)


def evaluate_density(kde, points, chunk=20000):
    """Evaluate `kde` at every row of `points`, in chunks (progress only;
    scipy already loops internally over whichever of fit-set/eval-set is
    smaller, so this does not change peak memory -- looping here is purely
    for progress visibility on large eval sets)."""
    out = np.empty(points.shape[0], dtype=np.float64)
    for s in range(0, points.shape[0], chunk):
        e = min(s + chunk, points.shape[0])
        out[s:e] = kde(points[s:e].T)
        print(f"    density evaluated {e:,}/{points.shape[0]:,}")
    return out


def _grid_kde(kde, xlim, ylim, grid_n):
    gx, gy = np.mgrid[xlim[0]:xlim[1]:complex(grid_n), ylim[0]:ylim[1]:complex(grid_n)]
    zz = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    return gx, gy, zz


def plot_kde_contour(density, err, out_path, rng, fit_n, grid_n=200, levels=25,
                     floor_frac=0.02, coarse_grid=120, pad=0.10, xlim=None, ylim=None, rho=None, print_scale=None):
    """Smooth 2-D KDE contour of log10(|error|) vs. log10(kernel density),
    cropped to the region with non-negligible density and with everything
    below that floor rendered white (rather than the colormap's darkest hue,
    which reads as "some density" when it should read as "essentially none").

    Fits on a `fit_n` subsample of the (x, y) pairs (fitting is the cost
    bottleneck). If `xlim`/`ylim` are not given explicitly, a coarse
    `coarse_grid` x `coarse_grid` pass over the full data range locates the
    region where density >= floor_frac * peak, and the final `grid_n` x
    `grid_n` grid is confined to that region (with `pad` padding) -- which is
    what lets this scale to the full point set instead of overplotting a
    per-point scatter while not wasting resolution on the near-empty tails.
    """
    x = np.log10(density)
    y = np.log10(np.clip(err, 1e-8, None))
    pts = np.column_stack([x, y])

    kde = fit_kde(pts, fit_n, rng)

    if xlim is None or ylim is None:
        # coarse pass over the data range widened by 40% on each side, so the floor contour closes inside the axes
        # instead of being clipped at the data extremes
        wx, wy = 0.4 * (x.max() - x.min()), 0.4 * (y.max() - y.min())
        gx0, gy0, zz0 = _grid_kde(kde, (x.min() - wx, x.max() + wx), (y.min() - wy, y.max() + wy), coarse_grid)
        floor = floor_frac * zz0.max()
        mask = zz0 >= floor
        if mask.any():
            xi, yi = np.where(mask)
            x0, x1 = gx0[xi, 0].min(), gx0[xi, 0].max()
            y0, y1 = gy0[0, yi].min(), gy0[0, yi].max()
            px, py = pad * (x1 - x0), pad * (y1 - y0)
            auto_xlim, auto_ylim = (x0 - px, x1 + px), (y0 - py, y1 + py)
        else:
            auto_xlim, auto_ylim = (x.min(), x.max()), (y.min(), y.max())
        if xlim is None:
            print(f"  auto x-range (pass --xlim to override): [{auto_xlim[0]:.2f}, {auto_xlim[1]:.2f}]")
        if ylim is None:
            print(f"  auto y-range (pass --ylim to override): [{auto_ylim[0]:.2f}, {auto_ylim[1]:.2f}]")
        xlim = xlim if xlim is not None else auto_xlim
        ylim = ylim if ylim is not None else auto_ylim

    gx, gy, zz = _grid_kde(kde, xlim, ylim, grid_n)
    floor = floor_frac * zz.max()  # recompute on the final (cropped, finer) grid

    cmap = plt.get_cmap(plot_style.SEQUENTIAL_CMAP).copy()
    cmap.set_under("white")
    level_vals = np.linspace(floor, zz.max(), levels)

    # print_scale = placed width / native width of the figure in the manuscript: sizes are then set to ACS print sizes (8 pt labels, 7 pt ticks/text)
    k = print_scale or 1.0
    if print_scale:
        plt.rcParams.update({"font.size": 7 / k, "axes.labelsize": 8 / k, "xtick.labelsize": 7 / k, "ytick.labelsize": 7 / k})
    fig, ax = plt.subplots(figsize=(7, 5.4))
    cf = ax.contourf(gx, gy, zz, levels=level_vals, cmap=cmap, extend="min")
    cb = fig.colorbar(cf, ax=ax)
    cb.set_label("point density in this plot (KDE)")
    ax.set_xlabel("log10(UMAP latent density)")
    ax.set_ylabel("log10(|error|)")
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    if rho is not None:
        ax.text(0.03, 0.03, f"Spearman = {rho:.3f}", transform=ax.transAxes,
               fontsize=(7 / k if print_scale else 13), ha="left", va="bottom")
    fig.tight_layout()
    plot_style.savefig(fig, out_path)
    plt.close(fig)
    print(f"  saved {out_path}.[png|pdf|svg]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedding", default="evaluation_results/readout_umap/embedding_all_umap_invariants.npz",
                    help="embedding_<tag>.npz or embedding_all_<tag>.npz from run_umap_readout.py")
    ap.add_argument("--output-dir", default="evaluation_results/readout_umap")
    ap.add_argument("--n-sample", type=int, default=0,
                    help="points randomly drawn from the embedding for this analysis; 0 = use all points. "
                         "Overridden by --sample-frac if given.")
    ap.add_argument("--sample-frac", type=float, default=None,
                    help="fraction (0-1] of points in --embedding to draw instead of --n-sample, "
                         "e.g. 0.2 for 20%% of all grid points in that file")
    ap.add_argument("--kde-fit-sample", type=int, default=10000,
                    help="subsample used to FIT the UMAP-space KDE (fitting cost is O(this size)); "
                         "evaluated at every analysis point regardless of --n-sample")
    ap.add_argument("--density-reference-embedding", default=None,
                    help="fit the UMAP-space density KDE on THIS embedding_<tag>.npz file's points instead of "
                         "--embedding's own points, then evaluate it at --embedding's points (e.g. transform "
                         "validation points through a reducer fit on training data, then ask how densely the "
                         "TRAINING manifold is populated at each validation point's location -- i.e. is this "
                         "held-out point in- or out-of-distribution relative to training, and does that predict "
                         "its error). Default (unset): self-density, as for the training-only figure.")
    ap.add_argument("--contour-kde-fit-sample", type=int, default=15000,
                    help="subsample used to fit the (density, error)-plane KDE for the contour plot")
    ap.add_argument("--contour-grid", type=int, default=200, help="grid resolution (per axis) for the contour")
    ap.add_argument("--density-floor-frac", type=float, default=0.02,
                    help="fraction of peak density below which the contour is cropped out and left white "
                         "(both the axis-limit crop and the white cutoff use this same fraction); "
                         "ignored on any axis fixed via --xlim/--ylim")
    ap.add_argument("--xlim", type=float, nargs=2, default=None, metavar=("XMIN", "XMAX"),
                    help="fix the log10(kernel density) axis range instead of auto-cropping to it")
    ap.add_argument("--ylim", type=float, nargs=2, default=None, metavar=("YMIN", "YMAX"),
                    help="fix the log10(|error|) axis range instead of auto-cropping to it")
    ap.add_argument("--eval-chunk", type=int, default=20000, help="chunk size for KDE evaluation progress")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prefix", default="density_vs_error")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    z = np.load(args.embedding, allow_pickle=True)
    emb_full, err_full = z["embedding"], z["abs_error"]
    print(f"loaded {emb_full.shape[0]:,} points from {args.embedding}")

    n_sample = args.n_sample
    if args.sample_frac is not None:
        n_sample = int(round(args.sample_frac * emb_full.shape[0]))
        print(f"--sample-frac {args.sample_frac} of {emb_full.shape[0]:,} -> n_sample={n_sample:,}")
    emb, err = subsample(emb_full, err_full, n_sample, rng)
    print(f"analysis set: {emb.shape[0]:,} points")

    if args.density_reference_embedding:
        ref = np.load(args.density_reference_embedding, allow_pickle=True)["embedding"]
        print(f"fitting UMAP-space KDE on {min(args.kde_fit_sample, ref.shape[0]):,} points "
              f"from --density-reference-embedding ({args.density_reference_embedding}, {ref.shape[0]:,} total)...")
    else:
        ref = emb
        print(f"fitting UMAP-space KDE on {min(args.kde_fit_sample, ref.shape[0]):,} points (self-density)...")
    kde = fit_kde(ref, args.kde_fit_sample, rng)

    print(f"evaluating density at {emb.shape[0]:,} points...")
    density = evaluate_density(kde, emb, chunk=args.eval_chunk)

    rho, pval = spearmanr(density, err)
    print(f"Spearman(density, |error|) = {rho:.4f} (p={pval:.2e})")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = args.prefix

    np.savez_compressed(out / f"{p}_data.npz", density=density, abs_error=err,
                        embedding=emb, spearman_rho=rho, spearman_p=pval)

    plot_kde_contour(density, err, out / f"{p}_kde_contour", rng,
                     args.contour_kde_fit_sample, grid_n=args.contour_grid,
                     floor_frac=args.density_floor_frac,
                     xlim=tuple(args.xlim) if args.xlim else None,
                     ylim=tuple(args.ylim) if args.ylim else None,
                     rho=rho)
    print("done.")


if __name__ == "__main__":
    main()
