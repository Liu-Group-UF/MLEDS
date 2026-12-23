#!/bin/bash
# UMA uma-s-1p1 (oc20 + omat heads) energies/forces on the 511 benchmark structures.
#SBATCH --job-name=mleds_uma
#SBATCH --output=slurm/%x.%j.out
#SBATCH --error=slurm/%x.%j.err
#SBATCH --time=04:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
set -eo pipefail
cd "${MLEDS_ROOT:?export MLEDS_ROOT=<repository root>}/workflow"
module purge; module load conda; conda activate fairchem
python 50_uma_benchmark.py
