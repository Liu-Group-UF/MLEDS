#!/bin/bash
# 0e-only UMAP fit on the training readout latents of the trained model
# (split_v2 train, 1327 structures), then overlay of Reaction_45_IS (test set, highest raw-NMAE structure) with its 50 highest-error probes.
# Submit from repo root: sbatch workflow/66_umap_project.sh
#SBATCH --job-name=mleds_umap
#SBATCH --output=slurmoutputs/R-%x.%j.out
#SBATCH --error=slurmoutputs/R-%x.%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96gb
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
#SBATCH --time=02:00:00
module load conda; conda activate charge3net
python py-scripts/project_structure_umap.py \
    --train-dir evaluation_results/readout_s43/train \
    --val-npz evaluation_results/readout_s43/test/Reaction_45_IS__idx503.npz \
    --feature-set scalars_0e \
    --cache evaluation_results/readout_s43/umap_reducer_0e_s43.joblib \
    --max-points 200000 --n-jobs -1 --top-n 50 --no-title --y-pad 0.25 \
    --output-dir evaluation_results/readout_s43/umap
