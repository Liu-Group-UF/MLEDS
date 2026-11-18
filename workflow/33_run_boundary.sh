#!/bin/bash
# AECCAR0 (NELM=1 LAECHG on the GT CHGCAR) + matched-reference C|C Bader boundary figure for one structure.
# Submit: sbatch --array=0-1 33_run_boundary.sh   (names below)
#SBATCH --job-name=mleds_bnd
#SBATCH --output=slurm/%x.%A_%a.out
#SBATCH --error=slurm/%x.%A_%a.err
#SBATCH --time=02:00:00
#SBATCH --mem-per-cpu=6gb
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --distribution=cyclic:cyclic
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
set -eo pipefail
REPO="${MLEDS_ROOT:?export MLEDS_ROOT=<repository root>}"; REV="$REPO/workflow"
NAME=$(printf '%s\n' Reaction_45_TS Reaction_45_IS | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p"); TAG=$(echo "$NAME" | tr 'A-Z' 'a-z')
SRC="$REPO/dft_gt/$NAME"; RUN="$REV/runs/aeccar/$NAME"; rm -rf "$RUN"; mkdir -p "$RUN"
for f in POSCAR POTCAR KPOINTS CHGCAR; do cp -f "$SRC/$f" "$RUN/$f"; done
sed -E '/^[[:space:]]*(ISTART|ICHARG|LCHARG|LAECHG|LWAVE|NCORE|NPAR|KPAR|NELM)[[:space:]]*=/Id' "$SRC/INCAR" > "$RUN/INCAR"
printf '\nISTART = 0\nICHARG = 1\nNELM = 1\nLCHARG = .FALSE.\nLAECHG = .TRUE.\nLWAVE = .FALSE.\nNCORE = 4\nKPAR = 2\n' >> "$RUN/INCAR"
cd "$RUN"; module purge; module load ${VASP_MODULES:-vasp/6.4.3}   # set VASP_MODULES for your cluster (VASP 6.4.3, vasp_std)
export OMP_NUM_THREADS=1 SRUN_CPUS_PER_TASK=1 SLURM_MPI_TYPE=pmix_v5
srun vasp_std > vasp.log 2>&1 || true
[ -s AECCAR0 ] || { echo "AECCAR0 missing"; tail -20 vasp.log; exit 1; }
rm -f CHG AECCAR1 AECCAR2 CHGCAR WAVECAR LOCPOT PROCAR DOSCAR vasprun.xml EIGENVAL vaspout.h5
module purge; module load conda; conda activate charge3net
cd "$REV"; python 33_bader_boundary.py --names "$NAME" --tag "$TAG"
