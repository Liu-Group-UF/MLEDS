#!/bin/bash
#SBATCH --job-name=mleds_nscfeval
#SBATCH --output=slurmoutputs/R-%x.%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16gb
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
#SBATCH --time=01:00:00
set -eo pipefail
cd "${MLEDS_ROOT:?export MLEDS_ROOT=<repository root>}/workflow"
module purge; module load conda; conda activate charge3net
python 23_nscf_eval.py
python 43_descriptors_nscf.py
