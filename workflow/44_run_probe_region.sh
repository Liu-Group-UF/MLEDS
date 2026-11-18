#!/bin/bash
#SBATCH --job-name=probe_region
#SBATCH --output=slurmoutputs/R-%x.%j.out
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16gb
#SBATCH --time=01:00:00
module load conda; conda activate charge3net
cd $MLEDS_ROOT/workflow
python 44_probe_region_fractions.py
