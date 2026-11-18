#!/bin/bash
#SBATCH --job-name=mleds_oracle_nmae
#SBATCH --output=slurm/%x.%j.out
#SBATCH --time=01:30:00
#SBATCH --mem=48gb
#SBATCH --cpus-per-task=4
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
cd $MLEDS_ROOT/workflow
module purge; module load conda; conda activate charge3net
python 29_oracle_nmae.py
