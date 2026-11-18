#!/bin/bash
# NOTE: atoms must come from data/mleds (the probes are in that frame).
# Real-space views (top-down + side yz cross-section) of the 50 highest-error probes of Reaction_45_IS.
# Submit from repo root: sbatch workflow/67_config_grid.sh
#SBATCH --job-name=mleds_cfggrid
#SBATCH --output=slurmoutputs/R-%x.%j.out
#SBATCH --error=slurmoutputs/R-%x.%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16gb
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
#SBATCH --time=00:20:00
module load conda; conda activate charge3net
python py-scripts/plot_config_grid_errors.py \
    --val-npz evaluation_results/readout_s43/test/Reaction_45_IS__idx503.npz \
    --atoms-pkl data/mleds/Reaction_45_IS_atoms.pkl \
    --top-n 50 --cu-alpha 0.3 --side yz --label-atoms \
    --output-dir evaluation_results/readout_s43/umap
