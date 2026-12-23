#!/bin/bash
# Descriptors of the trained model (41_descriptors.py).  Bench: NAMES="Reaction_45_IS Cu211_3x3x3_1" sbatch 41_run_descriptors.sh ; production: sbatch --array=0-19 41_run_descriptors.sh
#SBATCH --job-name=mleds_desc
#SBATCH --output=slurmoutputs/R-%x.%A_%a.out
#SBATCH --error=slurmoutputs/R-%x.%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
#SBATCH --time=04:00:00
set -eo pipefail
cd "${MLEDS_ROOT:?export MLEDS_ROOT=<repository root>}/workflow"
module purge; module load conda; conda activate charge3net
if [ -n "${NAMES:-}" ]; then python 41_descriptors.py --names $NAMES; else python 41_descriptors.py --task "$SLURM_ARRAY_TASK_ID" --ntasks 20; fi
