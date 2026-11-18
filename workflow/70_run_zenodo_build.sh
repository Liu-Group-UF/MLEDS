#!/bin/bash
#SBATCH --job-name=zenodo_v2
#SBATCH --output=slurmoutputs/R-%x.%j.out
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48gb
#SBATCH --time=08:00:00
module load conda; conda activate charge3net
cd $MLEDS_ROOT
python workflow/70_build_zenodo.py --jobs 8
