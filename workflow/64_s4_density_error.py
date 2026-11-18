#!/usr/bin/env python3
"""SI Fig. S4: grid-point |error| vs local density in the UMAP of the final-layer readout (0e scalars) features of the TRAINING set.
The 200,000 training probes of the UMAP fit (evaluation_results/readout_s43/umap_reducer_0e_s43.joblib.emb.npz) are re-identified by repeating the
error-stratified selection of py-scripts/project_structure_umap.py (seed 42); a Gaussian KDE (10,000-point fit) of the 2-D embedding gives each probe's local density.
Writes figures/si/S4_density_vs_error.* and results/si_s4_data.npz."""
import glob, sys
from pathlib import Path
import numpy as np
REV = Path(__file__).resolve().parent; REPO = REV.parent
sys.path.insert(0, str(REPO / "py-scripts"))
import plot_umap_density_vs_error as pu  # noqa: E402
from project_structure_umap import stratified_error_indices  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
TR = REPO / "evaluation_results/readout_s43/train"
files = sorted(glob.glob(str(TR / "*.npz"))); print(len(files), "training structures")
ae = np.concatenate([np.load(f, allow_pickle=True)["abs_error"] for f in files])
emb = np.load(REPO / "evaluation_results/readout_s43/umap_reducer_0e_s43.joblib.emb.npz")["train_emb"]
rng = np.random.default_rng(42)
sel = stratified_error_indices(ae, 200000, rng)
assert len(sel) == len(emb), (len(sel), len(emb))
err = ae[sel].astype(np.float64); print(f"{ae.size:,} training probes -> {len(sel):,} selected; |error| median {np.median(err):.2e}")
rng = np.random.default_rng(42)
kde = pu.fit_kde(emb, 10000, rng); dens = pu.evaluate_density(kde, emb, chunk=50000)
rho, p = spearmanr(dens, err); print(f"Spearman(density, |error|) = {rho:.4f}")
np.savez_compressed(REV / "results/si_s4_data.npz", density=dens, abs_error=err, spearman_rho=rho)
(REV / "figures/si").mkdir(parents=True, exist_ok=True)
pu.plot_kde_contour(dens, err, REV / "figures/si/S4_density_vs_error", rng, 15000, rho=rho)
