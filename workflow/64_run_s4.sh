#!/bin/bash
#SBATCH --job-name=mleds_s4
#SBATCH --output=slurm/%x.%j.out
#SBATCH --error=slurm/%x.%j.err
#SBATCH --time=01:30:00
#SBATCH --mem=48gb
#SBATCH --cpus-per-task=8
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
module load conda; conda activate charge3net
cd "${MLEDS_ROOT:?export MLEDS_ROOT=<repository root>}/workflow"
python 64_s4_density_error.py
