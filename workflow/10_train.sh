#!/bin/bash
# Train ChargE3Net on the MLEDS training split (data/mleds, split_v2.json: 1327 train / 50 validation structures).
# Configured for 1e6 steps, batch 32, lr 0.005, L1 loss, 100 training / 400 validation probes per structure (configs/train.yaml).
# The reported model (seed 43) ran into the 4-day wall-clock limit at step ~3.2e5; the checkpoint with the lowest validation NMAE
# (0.100 %, step 315,714) is the one used for all results (checkpoints/mleds_s43.pt). The trainer writes a new checkpoint.pt whenever
# the validation NMAE improves, so a timed-out run still leaves its best checkpoint.
# Submit:  SEED=43 sbatch 10_train.sh
#SBATCH --job-name=mleds_train
#SBATCH --output=slurm/R-%x.%j.out
#SBATCH --error=slurm/R-%x.%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=24gb
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
#SBATCH --gpus=1
#SBATCH --time=4-00:00:00
set -eo pipefail
cd "${MLEDS_ROOT:?export MLEDS_ROOT=<repository root>}"
module load conda; conda activate charge3net
SEED=${SEED:-43}
python src/train_from_config.py -cd configs -cn train.yaml -m seed=$SEED hydra.job.name=mleds_s${SEED}
