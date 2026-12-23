#!/bin/bash
# Quick check: NMAE of a checkpoint on 1000 randomly sampled grid points of each TEST structure (configs/test_probes.yaml).
# The numbers of the paper are full-grid (12_predict_fullgrid.sh + 15_evaluate_density.py).
# Submit:  CKPT=<checkpoint.pt> TAG=<name> sbatch 11_eval_probes.sh        -> evaluation_results/<name>/<job id>/test_set_nmape.csv
#SBATCH --job-name=mleds_eval
#SBATCH --output=slurm/R-%x.%j.out
#SBATCH --error=slurm/R-%x.%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=24gb
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
#SBATCH --gpus=1
#SBATCH --time=01:00:00
set -eo pipefail
cd "${MLEDS_ROOT:?export MLEDS_ROOT=<repository root>}"
module load conda; conda activate charge3net
CKPT=${CKPT:?checkpoint}; TAG=${TAG:?tag}
OUT=./evaluation_results/${TAG}
python src/test_from_config.py -cd configs -cn test_probes.yaml checkpoint_path=$CKPT log_dir=$OUT hydra.job.name=mleds_eval_$TAG
python workflow/17_report_nmae.py "$OUT${SLURM_JOB_ID:+/$SLURM_JOB_ID}/test_set_nmape.csv"   # the trainer writes to a subfolder named after the SLURM job
