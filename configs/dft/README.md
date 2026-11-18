# DFT settings

All reference calculations use VASP 6.4.3 with PBE (`GGA = PE`), PAW potentials `PAW_PBE Cu 22Jun2005`, `C 08Apr2002`,
`O 08Apr2002`, `H 15Jun2001`, a 450 eV cutoff, DFT-D3 with zero damping (`IVDW = 11`), `EDIFF = 1e-6`, and no spin polarization.
Slabs use a dipole correction along the surface normal (`LDIPOL`, `IDIPOL = 3`, `DIPOL = 0.5 0.5 0.5`) and are centred in the cell
(`workflow/01_prepare_slab.py`) so that the dipole reference is the centre of charge; a 4x4x1 Monkhorst-Pack k-mesh (VASP `Monkhorst-Pack` mode, unshifted, so Gamma is not included for even divisions; Gaussian smearing 0.05 eV).
Bulk cells use first-order Methfessel-Paxton smearing (0.1 eV) and 5x5x5 (Cu) or 4x4x3 (Cu_xO) meshes. `LMAXMIX = 4` is set for the Cu_xO slabs and the reaction-path structures (VASP default for the other adsorbate slabs and the bulk cells). The three INCAR templates here are representative; the exact input of every structure is in `data/dft_inputs/NAME/`.
