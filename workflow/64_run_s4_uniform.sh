#!/bin/bash
#SBATCH --job-name=mleds_s4u
#SBATCH --output=slurm/%x.%j.out
#SBATCH --error=slurm/%x.%j.err
#SBATCH --time=02:00:00
#SBATCH --mem=96gb
#SBATCH --cpus-per-task=16
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
module load conda; conda activate charge3net
cd $MLEDS_ROOT/workflow
python 64_s4_uniform.py
