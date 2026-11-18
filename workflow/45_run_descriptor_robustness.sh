#!/bin/bash
#SBATCH --job-name=desc_robust
#SBATCH --output=slurmoutputs/R-%x.%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
#SBATCH --time=04:00:00
module load conda; conda activate charge3net
cd $MLEDS_ROOT/workflow
if [ -n "${NAMES:-}" ]; then python 45_descriptor_robustness.py --names $NAMES; else python 45_descriptor_robustness.py --task "$SLURM_ARRAY_TASK_ID" --ntasks 20; fi
