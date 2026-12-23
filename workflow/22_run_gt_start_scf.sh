#!/bin/bash
# SCF iterations from the GROUND-TRUTH starting density (reference for density initialisation, not a strict bound), on the LATEST structures/labels (mleds):
# ICHARG=1 from the converged GT CHGCAR (dft_gt/NAME for the 249 centred slabs, also for the untouched ones),
# INCAR = the ML-start SCF INCAR of the same structure (21_run_ml_vasp.sh MODE=scf --aug); output goes to its own folder runs/gt_scf_init/ (nothing else is touched).
# Reference: loops_cold = cold-start SCF of the same GT run.  511 test structures (all_test_names.txt = relabel_test_names + nonrel_test_names).
# Submit: sbatch --array=0-510%40 22_run_gt_start_scf.sh        
#SBATCH --job-name=mleds_gtinit
#SBATCH --output=slurm/%x.%A_%a.out
#SBATCH --error=slurm/%x.%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --mem-per-cpu=2gb
#SBATCH --nodes=1
#SBATCH --ntasks=24
#SBATCH --distribution=cyclic:cyclic
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
set -eo pipefail
ulimit -c 0   # no core dumps: crashed VASP ranks wrote ~3 GB each
REPO="${MLEDS_ROOT:?export MLEDS_ROOT=<repository root>}"; REV="$REPO/workflow"
NAMES=${NAMES:-$REV/all_test_names.txt}
NAME=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$NAMES")
[ -z "$NAME" ] && { echo "no name for $SLURM_ARRAY_TASK_ID"; exit 1; }
GT="$REPO/dft_gt/$NAME"
RUN="$REV/runs/${OUTDIR:-gt_scf_init}/$NAME"; rm -rf "$RUN"; mkdir -p "$RUN"   # OUTDIR=gt_scf_init_rerun re-runs into a separate folder
echo "=== $(date): GT-init SCF $NAME (GT=$GT) ==="
for f in POSCAR POTCAR KPOINTS CHGCAR; do [ -s "$GT/$f" ] || { echo "$f missing in $GT"; exit 1; }; cp -f "$GT/$f" "$RUN/$f"; done
# INCAR: byte-for-byte the INCAR of the ML-start SCF of the same structure (runs/ml_scf_s43_aug/NAME/INCAR: GT SCF INCAR + ISTART=0, ICHARG=1,
# LCHARG/LWAVE off, and the NCORE=4/KPAR=2 parallelisation override on the 97 structures whose GT INCAR had none) -> identical settings.
MLI="$REV/runs/ml_scf_s43_aug/$NAME/INCAR"
if [ -s "$MLI" ]; then cp -f "$MLI" "$RUN/INCAR"; echo "INCAR copied from $MLI"
else sed -E '/^[[:space:]]*(ICHARG|LCHARG|LWAVE|ISTART)[[:space:]]*=/Id' "$GT/INCAR" > "$RUN/INCAR"; printf '\nISTART = 0\nICHARG = 1\nLCHARG = .FALSE.\nLWAVE = .FALSE.\n' >> "$RUN/INCAR"; fi
grep -q -E "^[[:space:]]*ICHARG[[:space:]]*=[[:space:]]*1[[:space:]]*(#.*)?$" "$RUN/INCAR" || { echo "INCAR does not have ICHARG = 1"; exit 1; }
cd "$RUN"
module purge; module load ${VASP_MODULES:-vasp/6.4.3}   # set VASP_MODULES for your cluster
export OMP_NUM_THREADS=1 SRUN_CPUS_PER_TASK=1 SLURM_MPI_TYPE=pmix_v5
srun vasp_std > vasp.log 2>&1 || true
grep -q "General timing" OUTCAR || { echo "VASP did not finish"; tail -20 vasp.log; exit 1; }
{ echo "name $NAME"; echo "mode gt_init"; echo "loops $(grep -c 'LOOP:' OUTCAR)"
  echo "E_init $(grep 'free  energy   TOTEN' OUTCAR | tail -1 | awk '{print $5}')"
  echo "E_gt $(grep -h 'free  energy   TOTEN' "$GT/OUTCAR" | tail -1 | awk '{print $5}')"
  echo "loops_cold $(grep -c 'LOOP:' "$GT/OUTCAR")"
  echo "elapsed_s $(grep -h 'Elapsed time' OUTCAR | awk '{print $4}')"; echo "elapsed_cold_s $(grep -h 'Elapsed time' "$GT/OUTCAR" | awk '{print $4}')"; } > RESULT.txt
cat RESULT.txt
rm -f CHGCAR CHG WAVECAR PROCAR LOCPOT DOSCAR vasprun.xml EIGENVAL XDATCAR PCDAT REPORT
