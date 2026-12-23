# DFT settings

All reference calculations use VASP 6.4.3 with PBE (`GGA = PE`), PAW potentials `PAW_PBE Cu 22Jun2005`, `C 08Apr2002`,
`O 08Apr2002`, `H 15Jun2001`, a 450 eV cutoff, DFT-D3 with zero damping (`IVDW = 11`), `EDIFF = 1e-6`, and no spin polarization.
Slabs use a dipole correction along the surface normal (`LDIPOL`, `IDIPOL = 3`, `DIPOL = 0.5 0.5 0.5`) and are centred in the cell
(`workflow/01_prepare_slab.py`) so that the dipole reference is the centre of charge; a 4x4x1 Monkhorst-Pack k-mesh (VASP `Monkhorst-Pack` mode, unshifted, so Gamma is not included for even divisions).
Bulk cells use 5x5x5 (Cu) or 4x4x3 (Cu_xO) meshes.

These settings differ between groups of structures:

| structures | n | `ISMEAR` | `SIGMA` (eV) | `PREC` | `LREAL` | `LMAXMIX` | `NELM` |
|---|---|---|---|---|---|---|---|
| bulk Cu | 50 | 1 | 0.1 | Normal | default | default | 100 |
| bulk Cu2O and CuO | 99 | 0 | 0.05 | Normal | default | default | 100 |
| Cu(100), Cu(110), Cu(111) slabs | 444 | 0 | 0.05 | Accurate | Auto | default | 100 |
| bare Cu(211) slabs | 39 | 1 | 0.1 | Normal | default | default | 100 |
| Cu_xO slabs | 613 | 0 | 0.05 | Normal | default | 4 | 200 |
| n-CO@Cu slabs | 380 | 0 | 0.05 | Normal | default | default | 100 |
| C_xH_yO_z@Cu slabs | 140 | 0 | 0.05 | Accurate | Auto | default | 100 |
| reaction structures, re-centred | 99 | 0 | 0.05 | Accurate | Auto | 4 | 200 |
| reaction structures, not re-centred | 24 | 0 | 0.05 | Accurate | Auto | default | 100 |

`ISMEAR = 1` is first-order Methfessel-Paxton smearing and `ISMEAR = 0` is Gaussian smearing. `LMAXMIX = 4` and `NELM = 200` belong to the
712 slabs that were re-centred and re-converged. Calculations on predicted densities keep the settings of the reference calculation of the same structure.
The 29 bulk test structures were recomputed with `LMAXMIX = 4` for the energies, forces and SCF counts in the paper (`workflow/35_*`); the inputs released here are those of the stored densities.

The three INCAR templates here are representative; the exact input of every structure is in `data/dft_inputs/NAME/`.
