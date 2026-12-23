<p align="center">
  <img src="assets/banner.svg" alt="MLEDS banner" width="900">
</p>

# MLEDS

**Assessing the Physical Fidelity of Machine-Learned Electron Densities for Surface and Interfacial Systems**

Code, configurations, dataset manifests, DFT inputs and the trained checkpoint behind the manuscript. A ChargE3Net model is trained
on valence (pseudo) electron densities of Cu-based bulk, surface and interface structures; its predictions are then evaluated on the
full real-space grid and propagated to derived quantities (dipoles, Bader charges, work functions, non-SCF energies and forces,
SCF acceleration), and compared with density-error descriptors and with a universal interatomic potential.

The learning target is the **valence density that VASP stores in the CHGCAR** (frozen-core PAW), not the all-electron density.
Quantities that need the density near the nuclei (Bader charges) add the frozen-core density (AECCAR0) to the valence density
identically on the ground-truth and the machine-learned side.

## What changed with respect to the first release (Zenodo v1)

* **712 of the 1,888 slabs were re-centred and re-converged** (all Cu_xO surfaces and the reaction structures that were off-centre: 445 train, 18 validation, 249 test) so that the dipole correction is referenced to the centre of charge of every slab. Their POSCARs and ground-truth densities differ from v1 and use `LMAXMIX = 4`.
* **The model was retrained** on these labels (`checkpoints/mleds_s43.pt`); v1 checkpoints are not compatible with the revised results.
* **New analyses:** work functions from the planar Hartree-plus-ionic potential on both slab faces, an oracle test that removes the dipole error with one scalar, SCF starts from the converged DFT density, a comparison with UMA, density-error descriptors, and bulk energies/forces and SCF counts with all PAW on-site occupancies (`LMAXMIX = 4`).
* **Zenodo v2 contains the ground-truth and ML-predicted densities, the updated structures and the result tables behind the manuscript.** Its description lists the differences from v1. Densities there are float32 NumPy arrays in e/Å³.

## Dataset

1,888 structures (`data/mleds/structures.csv`), split by held-out chemistry rather than at random (`data/mleds/split_v2.json`,
indices into `data/mleds/filelist.txt`):

| category (manuscript name) | in `structures.csv` | train / val / test | held-out rule |
|---|---|---|---|
| CuO/Cu bulk (strained, rattled Cu, Cu2O, CuO) | `CuO/Cu Bulk` | 116 / 4 / 29 | random |
| Cu metal surface (Cu(100/110/111/211), vacancies) | `Cu Metal Surface` | 428 / 16 / 39 | Cu(211) is test-only |
| Cu_xO surface (oxidised Cu(100/110/111/211), O vacancies) | `CuxO Surface` | 376 / 14 / 223 | Cu_xO on Cu(211) is test-only |
| n-CO@Cu (CO coverages) | `Cu Coverage` | 207 / 8 / 165 | Cu(410), Cu(711) are test-only |
| C_xH_yO_z@Cu (OC20-dense adsorbates) | `Cu+Adsorbate` | 108 / 4 / 28 | random |
| H2O + C_xH_yO_z@Cu (CO2RR elementary steps IS/TS/FS) | `Reaction` | 92 / 4 / 27 | reactions 39-47 are test-only |

The validation set (used for model selection) contains no bare or oxidised Cu(211) slab: its only Cu(211) members are three CO-covered
frames of the n-CO@Cu category (`Cu211_MCMC_frame_06_06`, `08_00`, `09_01`), whose Cu(211) facet is in the training set by design.

**Ground truth.** VASP 6.4.3, PBE, PAW (`PAW_PBE Cu 22Jun2005`, `C 08Apr2002`, `O 08Apr2002`, `H 15Jun2001`), 450 eV cutoff,
**DFT-D3 with zero damping (`IVDW = 11`)**, `EDIFF = 1e-6`, no spin polarisation, dipole correction along the surface normal for slabs
(`LDIPOL`, `IDIPOL = 3`, `DIPOL = 0.5 0.5 0.5`), unshifted Monkhorst-Pack meshes (4x4x1 for slabs; 5x5x5 / 4x4x3 for Cu / Cu_xO bulk).
Slabs are centred in the cell along the surface normal before the calculation (`workflow/01_prepare_slab.py`) so that the dipole
reference is the centre of charge. The exact `POSCAR`/`INCAR`/`KPOINTS` of every structure are in `data/dft_inputs/NAME/`;
representative templates with explanatory comments are in `configs/dft/`, with a table of the settings that differ
between groups of structures (smearing, precision, `LMAXMIX`, `NELM`). POTCAR files are licensed with VASP and are not distributed.

For the CuO/Cu bulk structures the stored densities are the original ones; the energy/force references and the SCF-start counts reported in the paper were recomputed with `LMAXMIX = 4`, because truncated PAW on-site occupancies at the default `LMAXMIX` otherwise set a 9-12 meV/atom floor for the bulk oxides (stages 35, `workflow/35_*`).

**Model.** ChargE3Net (`E3DensityModel`, lmax 4, 3 interaction layers, 500 channels per irrep, 4 A cutoff, 20 Gaussian radial
functions), probe-based: the density is predicted at arbitrary grid points. `checkpoints/mleds_s43.pt` is the model used for every
number in the paper. Three runs (seeds 42, 43 and 44) were configured for 1e6 steps and stopped at the 4-day wall-clock limit after ~3.2e5 steps;
their lowest validation NMAEs were 0.1006 %, 0.1005 % and 0.1022 %. The released checkpoint is the one with the lowest value (seed 43, step 315,714).

**Evaluation.** NMAE (`100 sum|rho_ML - rho_GT| / sum rho_GT`) is evaluated on **every grid point** of every test structure
(`configs/test_fullgrid.yaml`, `workflow/15_evaluate_density.py`). The 1000-probe evaluation of `configs/test_probes.yaml` is only a
quick check. Predicted densities are rescaled to the ground-truth electron count before derived properties are computed; the raw
count deviations are reported alongside (`results/eval/*/per_structure.csv`, columns `N_ML_raw`, `dN`).

## Repository layout

```
configs/            Hydra configs (train, full-grid test, 1000-probe test, model, data) and DFT templates (configs/dft)
data/mleds/         manifests: filelist.txt, split_v2.json, probe_counts.csv, structures.csv, test_shards/  (densities not tracked)
data/dft_inputs/    POSCAR / INCAR / KPOINTS of all 1,888 ground-truth calculations
checkpoints/        mleds_s43.pt  (trained model)
src_patch/          overlay on top of a charge3net checkout (model normalisation hook, trainer/test changes, data utilities)
scripts/            CHGCAR <-> npy/pkl conversion and probe-count utilities
py-scripts/         shared helpers (mleds_utils.py: categories, POSCAR/POTCAR parsing, Bader CHGCAR writer; plot style; UMAP tools)
workflow/           numbered stages of the pipeline (below); outputs go to workflow/{runs,results,figures}
environment/        conda environments (main; UMA baseline)
```

## Setup

1. Clone [charge3net](https://github.com/AIforGreatGood/charge3net) (MIT) and copy this repository's contents into the checkout root
   (`cp -r src_patch/* src/`, then `configs/`, `scripts/`, `py-scripts/`, `workflow/`, `data/`, `checkpoints/` next to `src/`).
2. `conda env create -f environment/environment.yml` (training, inference, analysis); `environment/environment-uma.yml` for the UMA baseline.
3. `export MLEDS_ROOT=<checkout root>`; every stage reads `$MLEDS_ROOT`. SLURM scripts contain `YOUR_ACCOUNT`/`YOUR_QOS` placeholders
   (or override on the command line: `sbatch --account=... --qos=...`) and load VASP with `module load ${VASP_MODULES:-vasp/6.4.3}`.
4. External tools: VASP 6.4.3 (`vasp_std`); the Henkelman `bader` code v1.05 (`export BADER_EXE=/path/to/bader`) and the VTST
   `chgsum.pl` (`export CHGSUM_PL=/path/to/chgsum.pl`) for the Bader stage.

The densities (CHGCAR-derived `NAME.npy` / `NAME_atoms.pkl`) and the ground-truth CHGCAR / OUTCAR files are too large for git; see
*Data availability*. They can also be regenerated from `data/dft_inputs` with stages 00-02.

## Workflow

Run from `workflow/` with `MLEDS_ROOT` exported. Each stage lists what it needs and what it writes.

| stage | script | purpose | writes |
|---|---|---|---|
| 00 | `00_setup_dft_gt.sh` | build `dft_gt/NAME` from `data/dft_inputs` (+ POTCAR from your `POTCAR_DIR`) | `dft_gt/` |
| 01 | `01_prepare_slab.py` | centre a slab along the surface normal (use for new structures; the released POSCARs are centred) | POSCAR |
| 02 | `02_run_gt_scf.sh` | ground-truth SCF and conversion to `data/mleds/NAME.npy` + `NAME_atoms.pkl` | `data/mleds`, `dft_gt/` |
| 03 | `03_run_sacd.sh`, `62_sacd_nmae.py` | atomic-superposition starting density (ICHARG=2, NELM=1) and its NMAE (SI Fig. S3) | `runs/sacd`, `results/sacd` |
| 04 | `04_audit_dataset.py` | QC of the dataset exactly as the model reads it (electron counts, charge centre, vacuum) | csv |
| 05 | `05_check_split.py` | verify `split_v2.json` against the held-out rules (Cu(211), Cu_xO on Cu(211), Cu(410)/Cu(711) CO coverages, reactions 39-47 are test-only; no Cu(211) slab in validation) and print the composition of each subset | stdout |
| 10 | `10_train.sh` | train (`configs/train.yaml`) | `results/charge3net/...` |
| 11 | `11_eval_probes.sh`, `17_report_nmae.py` | 1000-probe NMAE (quick check) | `evaluation_results/` |
| 12-14 | `12_predict_fullgrid.sh`, `13_merge_cubes.sh`, `14_combine_partials.py` | full-grid prediction of the 511 test structures (6 shards) | `evaluation_results/fullgrid_TAG/cubes` |
| 15-16 | `15_evaluate_density.py`, `16_run_evaluate_density.sh` | full-grid NMAE (raw / normalised), electron-count deviation, surface-normal dipole error (Fig. 2, 3a) | `results/eval/TAG` |
| 20 | `20_build_ml_chgcar.py` | CHGCAR from a predicted density (+ ground-truth PAW occupancies with `--aug`) | CHGCAR |
| 21 | `21_run_ml_vasp.sh` (`MODE=nscf`/`scf`) | non-SCF (ICHARG=11) and ML-start SCF VASP runs on the predicted density | `runs/ml_*` |
| 22 | `22_run_gt_start_scf.sh` | SCF started from the converged DFT density (reference for density initialisation, not a strict bound; Fig. 6) | `runs/gt_scf_init` |
| 23 | `23_nscf_eval.py`, `23_run_nscf_eval.sh` | non-SCF energy / force errors, reaction energies and barriers (Fig. 4a-b) | `results/nscf` |
| 24-26 | `24_run_wf_lvhar.sh`, `25_planar_potential.py`, `26_run_locpot_*.sh` | work functions with `LVHAR` (Hartree + ionic vacuum level) on both sides, planar potentials (Fig. 4c-d) | `runs/wf_lvhar_*` |
| 27 | `27_build_oracle.py`, `27_run_oracle.sh` | oracle test: remove the dipole error with one scalar and recompute the work function | `runs/oracleD_*` |
| 28-29 | `28_aggregate_wf.py`, `29_oracle_nmae.py`, `29_run_oracle_nmae.sh`, `29_oracle_summary.py` | work-function tables from the LVHAR runs and the oracle runs; NMAE and dipole of the oracle densities; summary by category | `results/wf_s43`, `results/oracleD_s43` |
| 35 | `35_run_bulk_lmx4_scfinit.sh`, `35_bulk_lmx4_nscf.py` | bulk CuO/Cu: SCF starts and non-SCF energy/force errors with `LMAXMIX = 4` (patches `results/nscf/per_structure.csv`, keeping the default-`LMAXMIX` table as `per_structure_lmaxmix2.csv`) | `runs/bulk_lmx4_scfinit`, `results/nscf` |
| 30-33 | `30_aeccar0.sh`, `31_bader.py`, `31_run_bader.sh`, `32_aggregate_bader.py`, `33_bader_boundary.py` | Bader charges with a matched frozen-core reference (AECCAR0 + valence on both sides); adsorbate-resolved errors; C-C basin boundary (Fig. 3c-d) | `results/bader` |
| 40-43 | `40_density_descriptors.py` (library), `41_descriptors.py`, `42_correlations.py`, `43_descriptors_nscf.py` | second-order Hartree + exchange error descriptor, planar error, reduced gradient; correlations with property errors (Fig. 5) | `results/descriptors` |
| 24 (check) | `24_run_wf_scf_check.sh`, `26_run_locpot_gt_scf.sh`, `24_wf_scf_check_aggregate.py` | SCF re-convergence of 17 slabs (16 smallest of their categories + the largest-error Cu_xO slab) with the Hartree-plus-ionic vacuum level, to check that the non-SCF work-function reference is equivalent to an SCF one | `runs/wf_scf_check`, `results/wf_scf_vs_nonscf_check.csv` |
| 45 | `45_descriptor_robustness.py`, `45_run_descriptor_robustness.sh`, `45_aggregate_robustness.py`, `45_descriptor_bootstrap.py`, `45_fixed_density_baseline.py` | density-floor sensitivity of the exchange term; bootstrap intervals of the Spearman correlations; energy/force of the exact DFT density against the SCF values | `results/descriptors`, `results/descriptor_spearman_bootstrap.csv`, `results/fixed_density_*_baseline_slabs.csv` |
| 44 | `44_probe_region_fractions.py`, `44_run_probe_region.sh` | share of high-error training probes within 2 Å of a slab face | `results/probe_region_fractions.csv` |
| 50-52 | `50_uma_benchmark.py`, `51_uma_add_d3.py`, `52_summarize_uma.py` | UMA (`uma-s-1p1`, OMat and OC20 heads) energies and forces, D3 added, per-element offsets fitted | `results/uma` |
| 69 | `69_collect_results.py` | collect every table behind the manuscript into one flat folder (adds the per-structure SCF-iteration table) | `workflow/results_release` |
| 60-68 | `60_manuscript_figs.py`, `61_si_figs.py`, `63_dipole_profile.py`, `64_s4_density_error.py`, `64_s4_uniform.py`, `64_run_s4_uniform.sh` (uniform-sample S4 data), `64_replot_s4.py` (S4 figure at print size), `65-67_*`, `68_schematic_aeccar.py` | figures of the main text and SI (PNG + PDF + SVG) | `workflow/figures` |

Run-directory tags used by the later stages: non-SCF runs `MODE=nscf TAG=s43` (`runs/ml_nscf_s43`), ML-start SCF `MODE=scf AUGSCF=1 TAG=s43_aug` (`runs/ml_scf_s43_aug`).

Typical order for the results in the paper, starting from the released checkpoint: `00 -> 02` (or download the densities), `12 -> 13 -> 15`,
`21 (nscf, scf) -> 23`, `24`, `30 -> 31 -> 32`, `41 -> 42 -> 43`, `22`, `27`, `50 -> 52`, `60 -> 61`.

## Figures of the manuscript and the scripts that make them

All figures are written as PNG, PDF and SVG to `workflow/figures/`. Inputs are the tables in `results/` (collected by `69_collect_results.py`; the same files are in the `results/` folder of the Zenodo record).

| manuscript figure | script | main inputs |
|---|---|---|
| Fig. 1 overview | hand-drawn schematic (not generated); `68_schematic_aeccar.py` draws a separate toy model of the AECCAR argument | – |
| Fig. 2 NMAE by category; UMAP of readout features with the 50 largest-error probes; structure views | `60_manuscript_figs.py 2`; panels b/c from `py-scripts/project_structure_umap.py`, `py-scripts/plot_config_grid_errors.py` (stages 65-67) | `results/eval/s43`, readout features and UMAP reducer |
| Fig. 3 dipole error; planar charge error of the worst slab; Bader charge error; Bader basin boundary | `60_manuscript_figs.py 3`, `63_dipole_profile.py`, `33_bader_boundary.py` | `results/eval/s43`, `results/bader` |
| Fig. 4 non-SCF energy, force and work-function errors; potential profile of the worst slab | `60_manuscript_figs.py 4` | `results/nscf`, `results/wf_s43`, `runs/wf_lvhar_s43` (`24_run_wf_lvhar.sh`) |
| Fig. 5 error vs density-error descriptor | `60_manuscript_figs.py 6` (writes `ms_fig6.*`) | `results/descriptors` (`41_descriptors.py`, `43_descriptors_nscf.py`) |
| Fig. 6 SCF iterations | `60_manuscript_figs.py 5` (writes `ms_fig5.*`) | `runs/ml_scf_s43_aug`, `runs/gt_scf_init`, `results/bulk_lmx4_scfinit.csv` |
| SI Figs. S1, S2 data distribution | `61_si_figs.py` (`s1_s2`) | `data/mleds/split_v2.json`, `structures.csv` |
| SI Fig. S3 SACD error | `61_si_figs.py` (`s3`); `62_sacd_nmae.py` | `results/sacd` |
| SI Fig. S4 density vs error (UMAP) | `64_s4_uniform.py`, `64_replot_s4.py` | readout features and reducer (stages 65-66) |
| SI Fig. S5 descriptor correlation grid | `61_si_figs.py` (`s5`) | `results/descriptors` |
| SI Fig. S6 Bader basin difference of the worst structure | `61_si_figs.py` (`s6`) | `results/bader`, `33_bader_boundary.py` |
| SI Fig. S7 work-function mechanism (planar density error) | `61_si_figs.py` (`s7`) | `63_dipole_profile.py` output, `runs/locpot_s43` (`26_run_locpot_ml.sh`) |
| SI Fig. S8 wall-clock of non-SCF vs SCF | `61_si_figs.py` (`s8`) | `runs/ml_nscf_s43`, `runs/ml_scf_s43_aug` |

The atomic-structure renderings placed inside Figs. 3b and 4d are exported by hand from the corresponding `POSCAR` (`data/dft_inputs/CuxO_Cu211_2x2xc_43/POSCAR`); the figure scripts skip them when the image files are absent.

## Checks included

* Slab centring: `python workflow/01_prepare_slab.py --check POSCAR` prints the offset of the ionic-charge centre from the cell centre.
* `workflow/05_check_split.py` verifies the held-out rules of the split.
* `workflow/04_audit_dataset.py` verifies, for every structure as the data loader reads it, the electron count, the charge centre and
  the vacuum gap.
* `scripts/check_predicted_density_normalization.py` checks that predicted cubes integrate to the expected electron count.

## Data availability

The checkpoint and all manifests are in this repository. The densities of the 1,888 structures, the ML-predicted densities of the 511 test structures, and the updated POSCAR/INCAR/KPOINTS files are archived on Zenodo, <https://doi.org/10.5281/zenodo.24350424> (**version 2**, the one that matches this repository; the concept DOI 10.5281/zenodo.22793769 always resolves to the latest version). Version 2 supersedes version 1, which held only the checkpoint and manifests of an earlier model and dataset. The description of that record lists the differences from version 1. Without the archive, the densities can be regenerated with stages 00-02 from `data/dft_inputs` (requires a VASP licence).

## License

MIT, see [LICENSE](LICENSE). Model code builds on charge3net (MIT, Copyright (c) 2023 Massachusetts Institute of Technology).
