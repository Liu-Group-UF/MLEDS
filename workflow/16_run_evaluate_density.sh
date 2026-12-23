#!/bin/bash
# Analysis of the full-grid predictions (raw/normalised NMAE, dipole error). Submit: TAG=s43 CUBES=<dir> sbatch --array=0-19 16_run_evaluate_density.sh
#SBATCH --job-name=mleds_eval_new
#SBATCH --output=slurm/%x.%A_%a.out
#SBATCH --error=slurm/%x.%A_%a.err
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24gb
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
set -eo pipefail
cd "${MLEDS_ROOT:?export MLEDS_ROOT=<repository root>}/workflow"
module purge; module load conda; conda activate charge3net
python 15_evaluate_density.py --cubes "${CUBES:?}" --tag "${TAG:?}" --task "$SLURM_ARRAY_TASK_ID" --ntasks 20
