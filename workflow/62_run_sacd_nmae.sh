#!/bin/bash
# Submit: sbatch --array=0-9 62_run_sacd_nmae.sh
#SBATCH --job-name=mleds_sacd
#SBATCH --output=slurm/%x.%A_%a.out
#SBATCH --error=slurm/%x.%A_%a.err
#SBATCH --time=02:00:00
#SBATCH --mem=48gb
#SBATCH --cpus-per-task=2
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
module load conda; conda activate charge3net
cd "${MLEDS_ROOT:?export MLEDS_ROOT=<repository root>}/workflow"
python 62_sacd_nmae.py --task $SLURM_ARRAY_TASK_ID --ntasks 10
