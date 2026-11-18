#!/usr/bin/env python3
"""SI Fig. S4, unbiased version: local UMAP density of the TRAINING probes (0e readout features) vs |error|.
The stored 200k-point embedding is error-stratified (20k per error decile), which over-represents high-error probes, so the density is estimated here on a
UNIFORM random sample of training probes (N_PER per structure) pushed through the saved scaler + reducer.  Writes figures/si/S4_density_vs_error.* and results/si_s4_uniform.npz."""
import glob, sys
from pathlib import Path
import numpy as np, joblib
REV = Path(__file__).resolve().parent; REPO = REV.parent
sys.path.insert(0, str(REPO / "py-scripts"))
import plot_umap_density_vs_error as pu  # noqa: E402
from project_structure_umap import get_features  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
N_PER = 250
TR = REPO / "evaluation_results/readout_s43/train"; C = REPO / "evaluation_results/readout_s43/umap_reducer_0e_s43.joblib"
files = sorted(glob.glob(str(TR / "*.npz"))); rng = np.random.default_rng(7)
X, E = [], []
for f in files:
    z = np.load(f, allow_pickle=True); a = z["abs_error"]; i = np.sort(rng.choice(len(a), min(N_PER, len(a)), replace=False))
    X.append(get_features(z, "scalars_0e")[i]); E.append(a[i])
X = np.concatenate(X).astype(np.float32); err = np.concatenate(E).astype(np.float64); print(f"{len(files)} structures -> {len(X):,} uniform probes", flush=True)
obj = joblib.load(C); sc, red = obj["scaler"], obj["reducer"]
Z = np.concatenate([red.transform(sc.transform(X[s:s + 40000])) for s in range(0, len(X), 40000)]); print("transformed", Z.shape, flush=True)
rng = np.random.default_rng(42)
kde = pu.fit_kde(Z, 10000, rng); dens = pu.evaluate_density(kde, Z, chunk=50000)
rho, _ = spearmanr(dens, err); print(f"Spearman(density, |error|) = {rho:.4f}  (n={len(err):,})")
np.savez_compressed(REV / "results/si_s4_uniform.npz", density=dens, abs_error=err, embedding=Z, spearman_rho=rho)
pu.plot_kde_contour(dens, err, REV / "figures/si/S4_density_vs_error", rng, 15000, rho=rho)
