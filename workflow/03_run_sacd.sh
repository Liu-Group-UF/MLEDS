#!/bin/bash
# Atomic-superposition (SACD) starting density of one structure: the ground-truth INCAR with ICHARG = 2, ISTART = 0, NELM = 1;
# the CHGCAR written after this single iteration is the SACD reference of SI Fig. S3. Output: runs/sacd/NAME/CHGCAR.
# Submit: sbatch --array=0-510 03_run_sacd.sh        (NAMES defaults to the 511 test structures)
#SBATCH --job-name=mleds_sacd
#SBATCH --output=slurm/%x.%A_%a.out
#SBATCH --error=slurm/%x.%A_%a.err
#SBATCH --time=01:00:00
#SBATCH --mem-per-cpu=3gb
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --distribution=cyclic:cyclic
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
set -eo pipefail
REPO="${MLEDS_ROOT:?export MLEDS_ROOT=<repository root>}"; REV="$REPO/workflow"
NAMES=${NAMES:-$REV/test_names.txt}
NAME=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$NAMES"); SRC="$REPO/dft_gt/$NAME"; RUN="$REV/runs/sacd/$NAME"
rm -rf "$RUN"; mkdir -p "$RUN"; echo "=== $(date): $NAME ==="
for f in POSCAR POTCAR KPOINTS; do cp -f "$SRC/$f" "$RUN/$f"; done
sed -E '/^[[:space:]]*(ISTART|ICHARG|LCHARG|LWAVE|NCORE|NPAR|KPAR|NELM)[[:space:]]*=/Id' "$SRC/INCAR" > "$RUN/INCAR"
printf '\nISTART = 0\nICHARG = 2\nNELM = 1\nLCHARG = .TRUE.\nLWAVE = .FALSE.\nNCORE = 4\nKPAR = 2\n' >> "$RUN/INCAR"
cd "$RUN"; module purge; module load ${VASP_MODULES:-vasp/6.4.3}   # set VASP_MODULES for your cluster
export OMP_NUM_THREADS=1 SRUN_CPUS_PER_TASK=1 SLURM_MPI_TYPE=pmix_v5
srun vasp_std > vasp.log 2>&1 || true
[ -s CHGCAR ] || { echo "CHGCAR missing"; tail -20 vasp.log; exit 1; }
rm -f WAVECAR CHG PROCAR DOSCAR vasprun.xml
