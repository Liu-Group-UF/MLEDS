#!/usr/bin/env python3
"""Re-draw SI Fig. S4 (density vs error KDE contour) from the saved uniform-sample data (results/si_s4_uniform.npz) with ACS print font sizes.
No new calculation: the data come from 64_s4_uniform.py.  K = placed width (0.6 * 6.5 in) / native width (6.7 in) = 0.58."""
import sys
from pathlib import Path
import numpy as np
REV = Path(__file__).resolve().parent; REPO = REV.parent
sys.path.insert(0, str(REPO / "py-scripts"))
import plot_umap_density_vs_error as pu  # noqa: E402
z = np.load(REV / "results/si_s4_uniform.npz")
rng = np.random.default_rng(42)
pu.plot_kde_contour(z["density"], z["abs_error"], REV / "figures/si/S4_density_vs_error", rng, 15000, rho=float(z["spearman_rho"]), print_scale=0.58)
