#!/bin/bash
# AECCAR0 (NELM=1 LAECHG on the mleds GT CHGCAR) + 31_bader.py for the 511 test structures.
# Submit pilot: sbatch --array=190,258,278 31_run_bader.sh ; full: sbatch --array=0-510%24 31_run_bader.sh
#SBATCH --job-name=mleds_bader39
#SBATCH --output=slurm/%x.%A_%a.out
#SBATCH --error=slurm/%x.%A_%a.err
#SBATCH --time=03:00:00
#SBATCH --mem-per-cpu=3gb
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --distribution=cyclic:cyclic
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
set -eo pipefail
REPO="${MLEDS_ROOT:?export MLEDS_ROOT=<repository root>}"; REV="$REPO/workflow"
NAME=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$REV/test_names.txt"); [ -z "$NAME" ] && { echo "no name"; exit 1; }
GT="$REPO/dft_gt/$NAME"
RUN="$REV/runs/bader/$NAME"
[ -s "$RUN/bader.json" ] && { echo "already done: $NAME"; exit 0; }
rm -rf "$RUN"; mkdir -p "$RUN"; echo "=== $(date): $NAME (GT=$GT) ==="
for f in POSCAR POTCAR KPOINTS CHGCAR; do cp -f "$GT/$f" "$RUN/$f"; done
sed -E '/^[[:space:]]*(ISTART|ICHARG|LCHARG|LAECHG|LWAVE|NCORE|NPAR|KPAR|NELM)[[:space:]]*=/Id' "$GT/INCAR" > "$RUN/INCAR"
printf '\nISTART = 0\nICHARG = 1\nNELM = 1\nLCHARG = .FALSE.\nLAECHG = .TRUE.\nLWAVE = .FALSE.\nNCORE = 4\nKPAR = 2\n' >> "$RUN/INCAR"
cd "$RUN"; cp CHGCAR CHGCAR.gt_check
module purge; module load ${VASP_MODULES:-vasp/6.4.3}   # set VASP_MODULES for your cluster (VASP 6.4.3, vasp_std)
export OMP_NUM_THREADS=1 SRUN_CPUS_PER_TASK=1 SLURM_MPI_TYPE=pmix_v5
srun vasp_std > vasp.log 2>&1 || true
[ -s AECCAR0 ] || { echo "AECCAR0 missing"; tail -20 vasp.log; exit 1; }
cmp -s CHGCAR CHGCAR.gt_check || { echo "CHGCAR was modified by VASP"; exit 1; }
module purge; module load conda; conda activate charge3net
cd "$REV"; python 31_bader.py --name "$NAME" --rundir "$RUN" --ml-npy "$REPO/evaluation_results/fullgrid_s43/cubes/$NAME.npy"
cd "$RUN" && rm -f CHG AECCAR0 AECCAR1 AECCAR2 CHGCAR CHGCAR.gt_check ML_CHGCAR REF_GT REF_ML WAVECAR LOCPOT PROCAR DOSCAR vasprun.xml EIGENVAL vaspout.h5 XDATCAR PCDAT REPORT
