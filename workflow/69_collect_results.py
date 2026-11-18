#!/usr/bin/env python3
"""Collect every table and sample dataset behind the manuscript's numbers and figures into one flat folder (default results_release/),
under descriptive file names.  Nothing is recomputed except the per-structure SCF
iteration table, which is assembled with the same readers as the figures (60_manuscript_figs.load_scf / load_gt_start).
Usage: python 69_collect_results.py [--out DIR]"""
import argparse, importlib.util, shutil
from pathlib import Path
import pandas as pd

REV = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(REV / "results_release")); a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
R = REV / "results"
COPY = {  # destination name <- source (relative to revision directory)
    "density_errors_per_structure.csv": "results/eval/s43/per_structure.csv",
    "nscf_energy_force_per_structure.csv": "results/nscf/per_structure.csv",
    "nscf_energy_force_bulk_default_lmaxmix.csv": "results/nscf/per_structure_lmaxmix2.csv",
    "reaction_energies_and_barriers.csv": "results/nscf/reaction.csv",
    "work_function_per_slab.csv": "results/wf_s43/per_slab.csv",
    "work_function_scf_vs_nonscf_check.csv": "results/wf_scf_vs_nonscf_check.csv",
    "oracle_work_function_per_slab.csv": "results/oracleD_s43/per_slab.csv",
    "oracle_nmae_dipole.csv": "results/oracleD_s43/nmae_dipole.csv",
    "oracle_summary_by_category.csv": "results/oracleD_s43/summary_by_category.csv",
    "bader_charge_errors_per_structure.csv": "results/bader/per_structure.csv",
    "bader_charge_errors_per_atom.csv": "results/bader/per_atom.csv",
    "density_error_descriptors_per_structure.csv": "results/descriptors/descriptors_per_structure.csv",
    "descriptor_correlations_structure_properties.csv": "results/descriptors/corr_structure.csv",
    "descriptor_correlations_nscf_properties.csv": "results/descriptors/corr_nscf.csv",
    "descriptor_spearman_bootstrap.csv": "results/descriptor_spearman_bootstrap.csv",
    "descriptor_density_floor_sensitivity.csv": "results/descriptors/robustness_summary.csv",
    "fixed_density_energy_baseline_slabs.csv": "results/fixed_density_baseline_slabs.csv",
    "fixed_density_force_baseline_slabs.csv": "results/fixed_density_force_baseline_slabs.csv",
    "bulk_lmaxmix4_scf_iterations.csv": "results/bulk_lmx4_scfinit.csv",
    "bulk_lmaxmix4_nscf_errors.csv": "results/bulk_lmx4_nscf.csv",
    "scf_gt_start_recovered_runs.csv": "results/gt_start_recovered.csv",
    "probe_region_fractions.csv": "results/probe_region_fractions.csv",
    "sacd_nmae_per_structure.csv": "figures/si/S3_sacd_nmae.csv",
    "uma_per_structure.csv": "results/uma/uma_d3_per_structure.csv",
    "uma_summary_by_category.csv": "results/uma/uma_summary_by_category.csv",
    "kde_density_vs_error_sample.npz": "results/si_s4_uniform.npz",
}
for dst, src in COPY.items():
    shutil.copy2(REV / src, out / dst)
# density_errors_per_structure.csv: drop the columns of the earlier model (old_*) and the "new_" prefix of the current ones
de = pd.read_csv(out / "density_errors_per_structure.csv")
de = de[[c for c in de.columns if not c.startswith("old_")]].rename(columns=lambda c: c[4:] if c.startswith("new_") else c)
de.to_csv(out / "density_errors_per_structure.csv", index=False)
ec = pd.read_csv(R / "electron_count_s43.csv").rename(columns={"Unnamed: 0": "name"}); ec.to_csv(out / "electron_count_per_structure.csv", index=False)

spec = importlib.util.spec_from_file_location("m", REV / "60_manuscript_figs.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
df = m.load_all()[["name", "category"]]
scf = m.load_scf().rename(columns={"n_cold": "scf_steps_cold", "n_ml": "scf_steps_ml_start"}).merge(m.load_gt_start().rename(columns={"n_gt": "scf_steps_dft_start"}), on="name", how="left")
df.merge(scf, on="name", how="left").to_csv(out / "scf_iterations_per_structure.csv", index=False)
print(len(COPY) + 2, "files in", out)
