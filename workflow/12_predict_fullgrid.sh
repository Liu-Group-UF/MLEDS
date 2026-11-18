#!/bin/bash
# Full-grid density prediction (every grid point; raw output, no normalisation) for the 511 test structures, sharded over 6 array tasks
# (data/mleds/test_shards/split_test_shard{0..5}.json, stride-6 slices of the test list). Merge with 13_merge_cubes.sh.
# Submit:  CKPT=<checkpoint.pt> TAG=s43 sbatch --array=0-5 12_predict_fullgrid.sh
#SBATCH --job-name=mleds_predict
#SBATCH --output=slurm/R-%x.%A_%a.out
#SBATCH --error=slurm/R-%x.%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=24gb
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
#SBATCH --gpus=1
#SBATCH --time=06:00:00
set -eo pipefail
cd "${MLEDS_ROOT:?export MLEDS_ROOT=<repository root>}"
module load conda; conda activate charge3net
CKPT=${CKPT:?checkpoint}; TAG=${TAG:?tag}; S=$SLURM_ARRAY_TASK_ID
OUT=./evaluation_results/fullgrid_${TAG}/shard$S
python src/test_from_config.py -cd configs -cn test_fullgrid.yaml \
  checkpoint_path=$CKPT log_dir=$OUT hydra.job.name=mleds_predict_${TAG}_$S \
  data.split_file=./data/mleds/test_shards/split_test_shard$S.json
ls $OUT/cubes | wc -l
