#!/bin/bash
# Readout-latent extraction for the seed-43 model on data/mleds / split_v2.
#   MODE=train : one TRAINING structure per array task (split_v2 train = 1327, 0-1326), 3500 interface + 1000 bulk probes
#   MODE=r45   : Reaction_45_IS from the TEST split, denser sampling (6000 + 3000), for the error-landscape figures
# Submit from repo root:  MODE=train sbatch --array=0-1326%50 workflow/65_extract_readout.sh   |   MODE=r45 sbatch workflow/65_extract_readout.sh
#SBATCH --job-name=mleds_readout
#SBATCH --output=slurmoutputs/R-%x.%A_%a.out
#SBATCH --error=slurmoutputs/R-%x.%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16gb
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
#SBATCH --gpus=1
#SBATCH --time=01:00:00
module load conda; conda activate charge3net
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODE=${MODE:?train|r45}
OUT=evaluation_results/readout_s43
COMMON="--config-dir configs --config-name test_fullgrid --override input_dir=./data/mleds --override checkpoint_path=${CKPT:-./checkpoints/mleds_s43.pt} --override log_dir=$OUT/hydra_tmp_${SLURM_JOB_ID} --sampling interface --interface-radius 4.0 --max-probes-batch 1500 --adsorbate-elements C H O N"
if [ "$MODE" = train ]; then
  python py-scripts/extract_readout_features.py $COMMON --split train --index ${SLURM_ARRAY_TASK_ID:?} --n-interface 3500 --n-bulk 1000 --output-dir $OUT/train
else
  python py-scripts/extract_readout_features.py $COMMON --split test --filename Reaction_45_IS --n-interface 6000 --n-bulk 3000 --output-dir $OUT/test
fi
