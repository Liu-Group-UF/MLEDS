# MLEDS: Assessing the Physical Fidelity of Machine-Learned Electron Densities for Surface and Interfacial Systems — version 2

**Creators:** Cheng Zeng, Mingjie Liu (University of Florida) · **License:** MIT · **Previous version:** doi:10.5281/zenodo.22793770 (v1; concept doi:10.5281/zenodo.22793769)

## What is different from version 1 (read this first)

Version 2 supersedes version 1. **Models, structures, and densities of the two versions are not interchangeable.**

1. **Re-centred and re-converged slabs.** In version 1 the dipole correction of the ground-truth calculations was referenced to the cell centre (`DIPOL = 0.5 0.5 0.5`) for every slab, which is not the centre of charge for slabs that sit off-centre in the cell; this affects the work function and the dipole. In version 2 every slab whose ionic charge centre deviated from the cell centre along the surface normal by more than 0.05 (fractional) was translated to the cell centre and its density was re-converged with the dipole reference at the cell centre: **712 of the 1,888 structures** (445 training, 18 validation, 249 test: all 613 Cu_xO surfaces and 99 reaction structures). Their `POSCAR` files and ground-truth densities differ from version 1 by a translation along z plus the re-converged density; use the version-2 files only. The other 1,176 structures are unchanged. The 712 re-converged calculations also use `LMAXMIX = 4`; the other 1,176 use the VASP default. For the n-CO@Cu, C_xH_yO_z@Cu, and Cu metal-surface slabs among them, a non-SCF calculation on the exact converged density reproduces the self-consistent free energy only to a median of about 0.4 meV/atom (for the re-converged slabs and the bulk structures the agreement is better than 0.01 meV/atom); this is a procedural offset to keep in mind when comparing small energy errors. For the CuO/Cu bulk structures, the energy and force references in the manuscript were recomputed with `LMAXMIX = 4` (the stored bulk densities are the original ones).
2. **Retrained model.** `model/mleds_s43.pt` was trained on the version-2 labels (seed 43, 3.2×10^5 of 10^6 planned steps, stopped at the 4-day limit; best validation NMAE 0.100 % at step 315,714). The version-1 checkpoint (`charge3net_model.pt`, trained on the version-1 labels) is not the model of the revised manuscript.
3. **Data are now included.** The version-1 record contained only the checkpoint and manifests. Version 2 contains **both the ground-truth (DFT) valence densities and the ML-predicted densities**, and the updated structures:
   * `ground_truth_densities/` — ground-truth densities of all **1,888** structures (1,377 training/validation + 511 test);
   * `ml_predicted_densities/` — densities predicted by the version-2 model for the **511 held-out test structures**, on the same grids as the ground truth;
   * `structures/dft_inputs.tar` — the updated `POSCAR`, `INCAR`, and `KPOINTS` of every ground-truth calculation (POTCAR files are VASP-licensed and are not distributed).
4. **Format changes.** Densities are plain NumPy arrays instead of version-1's CHGCAR text: float32, three-dimensional, shape `(Nx, Ny, Nz)` in the order of the cell vectors, unit e/Å³ (`rho.sum() * cell_volume / (Nx*Ny*Nz)` is the valence electron count). The training labels in the source repository are stored as float64 with a second, identically zero, channel; this was dropped, and the float32 rounding (≈10⁻⁷ relative) is far below the 0.1 % density error of the model.
5. **Same splits.** The train/validation/test membership (`manifests/split_v2.json`, indices into `manifests/filelist.txt`) is identical to version 1: 1,327 / 50 / 511 structures, with Cu(211) oxide and bare Cu(211) slabs, the Cu(410) and Cu(711) CO-covered slabs, and reactions 39–47 held out for test.

## Contents

**File names on Zenodo are flat.** Zenodo does not store folders, so a file `folder/name` appears as `folder__name` (for example `ground_truth_densities/gt_densities_part01_of_08.tar` is listed as `ground_truth_densities__gt_densities_part01_of_08.tar`, and `results/work_function_per_slab.csv` as `results__work_function_per_slab.csv`). The tree below and the paths in `checksums.sha256` use the folder form; to restore it, split each name at the first `__` and put the file in that folder.

```
README.md, zenodo_metadata.json, checksums.sha256   (SHA-256 of every file)
model/mleds_s43.pt                                   trained ChargE3Net checkpoint
manifests/
  filelist.txt  split_v2.json  probe_counts.csv       structure order, split, grid shape per structure
  structures.csv                                      index, name, category, split, atoms, formula, slab flag
  test_structures.txt                                 the 511 test names
structures/dft_inputs.tar                             NAME/{POSCAR,INCAR,KPOINTS}, 1,888 structures
ground_truth_densities/gt_densities_partNN_of_MM.tar  NAME.npy + NAME_atoms.pkl (ASE Atoms of the density grid)
ml_predicted_densities/ml_predicted_partNN_of_MM.tar  NAME.npy, raw model output, 511 test structures
results/                                              tables behind every number and figure of the manuscript (CSV). Numbers in brackets are the stage numbers of the scripts in `workflow/` of the GitHub repository that produce the table (e.g. [15] = `15_evaluate_density.py`, [24-28] = work-function stages 24 to 28):
  density_errors_per_structure.csv                    NMAE (raw and normalised), electron-count deviation, dipole error, per test structure [15]
  electron_count_per_structure.csv                    ground-truth and predicted electron counts, per test structure [15]
  sacd_nmae_per_structure.csv                         NMAE of the atomic-superposition starting density, SI Fig. S3 [62]
  kde_density_vs_error_sample.npz                     uniform grid-point sample (UMAP-space density, |error|) behind SI Fig. S4 [64]
  nscf_energy_force_per_structure.csv                 non-SCF energy and force errors (bulk rows with LMAXMIX = 4) [23, 35]
  nscf_energy_force_bulk_default_lmaxmix.csv          the same table before the LMAXMIX = 4 bulk update
  reaction_energies_and_barriers.csv                  reaction energies and barriers, DFT and ML [23]
  work_function_per_slab.csv                          work functions on both faces: non-SCF on the DFT density and on the ML density [24-28]
  work_function_scf_vs_nonscf_check.csv               work function of an SCF re-convergence vs the non-SCF reference, 17 slabs [24]
  oracle_work_function_per_slab.csv, oracle_nmae_dipole.csv, oracle_summary_by_category.csv
                                                      one-scalar dipole-removal ("oracle") test on 60 slabs [27-29]
  bader_charge_errors_per_structure.csv, bader_charge_errors_per_atom.csv
                                                      Bader-charge errors with matched frozen-core reference [30-33]
  scf_iterations_per_structure.csv                    SCF steps from the default start, from the ML density and from the DFT density, 511 test structures [21, 22, 35]
  scf_gt_start_recovered_runs.csv                     DFT-start SCF counts of runs that stopped after convergence (read from OSZICAR)
  bulk_lmaxmix4_scf_iterations.csv, bulk_lmaxmix4_nscf_errors.csv
                                                      CuO/Cu bulk recomputed with LMAXMIX = 4 [35]
  density_error_descriptors_per_structure.csv         density-error descriptors (Hartree, exchange kernel, planar error, reduced gradient) [40, 41, 43]
  descriptor_correlations_structure_properties.csv, descriptor_correlations_nscf_properties.csv
                                                      Spearman correlations (pooled, within category, category share) [42]
  descriptor_spearman_bootstrap.csv                   bootstrap 95 % intervals of the Spearman correlations [45]
  descriptor_density_floor_sensitivity.csv            sensitivity of the exchange term to the density floor [45]
  fixed_density_energy_baseline_slabs.csv, fixed_density_force_baseline_slabs.csv
                                                      non-SCF energy and force of the exact DFT density against the SCF values [45]
  probe_region_fractions.csv                          share of high-error probes within 2 Å of a slab face [44]
  uma_per_structure.csv, uma_summary_by_category.csv  universal interatomic potential (UMA) energies and forces [50-52]
```

Every `.tar` part is an independent, uncompressed archive of complete structures; extract the parts you need (`tar -xf gt_densities_part01_of_NN.tar`). Do not unpickle `*_atoms.pkl` files from untrusted sources; they are ASE `Atoms` objects (`pickle.load`).

## Conventions that matter when you use the data

* **Raw predictions are not electron-count normalised.** The manuscript rescales each predicted density to the ground-truth electron count before computing derived properties (`rho_ml * N_gt / N_ml`); NMAE is `100 * sum|rho_ml - rho_gt| / sum(rho_gt)`.
* **Valence density only.** The target is the valence (pseudo) density stored in the VASP CHGCAR, not the all-electron density.
* **Ground truth:** VASP 6.4.3, PBE, PAW (Cu 22Jun2005, C 08Apr2002, O 08Apr2002, H 15Jun2001), 450 eV, DFT-D3 (zero damping), `EDIFF = 1e-6`, no spin polarisation, dipole correction along the surface normal for slabs.
* **Categories** (`structures.csv`): `CuO/Cu Bulk`, `Cu Metal Surface`, `CuxO Surface`, `Cu Coverage` (n-CO@Cu), `Cu+Adsorbate` (C_xH_yO_z@Cu), `Reaction` (H2O + C_xH_yO_z@Cu, IS/TS/FS).
* Code, configurations, and the workflow that produced the results: the GitHub repository of this study (see the manuscript's data and code availability statement).

## Loading an array

```python
import numpy as np, pickle
rho_gt = np.load("2066_Cu72C2H5O.npy")                 # (Nx, Ny, Nz), e/Å^3
atoms  = pickle.load(open("2066_Cu72C2H5O_atoms.pkl", "rb"))
n_el   = rho_gt.sum() * atoms.get_volume() / rho_gt.size
```
