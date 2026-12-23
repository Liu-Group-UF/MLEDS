#!/bin/bash
# Add D3 (torch-dftd, zero damping, PBE) to saved UMA forces/energies.
#SBATCH --job-name=mleds_uma_d3
#SBATCH --output=slurm/%x.%j.out
#SBATCH --error=slurm/%x.%j.err
#SBATCH --time=03:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
set -eo pipefail
cd "${MLEDS_ROOT:?export MLEDS_ROOT=<repository root>}/workflow"
module purge; module load conda; conda activate fairchem
python 51_uma_add_d3.py
