#!/bin/bash
# Bulk CuO/Cu: SCF iterations from the DFT density vs from the ML density when the GROUND-TRUTH CHGCAR carries the full PAW on-site occupancies (LMAXMIX=4).
# Test of why the DFT-density start (22_run_gt_start_scf.sh, default LMAXMIX=2 CHGCAR) is not faster than the ML start for the 29 bulk structures.
# Array index i -> structure i/2 of bulk_names.txt ; even = gt (ICHARG=1 from runs/lmaxmix4_rerun/NAME/scf/CHGCAR), odd = ml (ML density + occupancies of that CHGCAR).
# INCAR = the ML-start SCF INCAR of the same structure (runs/ml_scf_s43_aug) + LMAXMIX=4.  Cold-start reference with LMAXMIX=4: runs/lmaxmix4_rerun/NAME/scf/OSZICAR.
# Output: runs/bulk_lmx4_scfinit/NAME/{gt,ml}/RESULT.txt.   Submit: sbatch --array=0-57%24 35_run_bulk_lmx4_scfinit.sh
#SBATCH --job-name=mleds_bulklmx4
#SBATCH --output=slurm/%x.%A_%a.out
#SBATCH --error=slurm/%x.%A_%a.err
#SBATCH --time=02:00:00
#SBATCH --mem-per-cpu=2gb
#SBATCH --nodes=1
#SBATCH --ntasks=24
#SBATCH --distribution=cyclic:cyclic
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
set -eo pipefail
ulimit -c 0
REPO="${MLEDS_ROOT:?export MLEDS_ROOT=<repository root>}"; REV="$REPO/workflow"
I=$SLURM_ARRAY_TASK_ID; NAME=$(sed -n "$((I / 2 + 1))p" "$REV/bulk_names.txt"); WHICH=$([ $((I % 2)) = 0 ] && echo gt || echo ml)
[ -z "$NAME" ] && { echo "no name for $I"; exit 1; }
SCF="$REV/runs/lmaxmix4_rerun/$NAME/scf"; [ -s "$SCF/CHGCAR" ] || { echo "missing $SCF/CHGCAR"; exit 1; }
RUN="$REV/runs/bulk_lmx4_scfinit/$NAME/$WHICH"; rm -rf "$RUN"; mkdir -p "$RUN"
echo "=== $(date): bulk LMAXMIX=4 SCF start $NAME $WHICH ==="
for f in POSCAR POTCAR KPOINTS; do cp -f "$SCF/$f" "$RUN/$f"; done
if [ "$WHICH" = gt ]; then cp -f "$SCF/CHGCAR" "$RUN/CHGCAR"
else module purge; module load conda; conda activate charge3net
  ( cd "$REV" && python 20_build_ml_chgcar.py --name "$NAME" --ml-npy "$REPO/evaluation_results/fullgrid_s43/cubes/$NAME.npy" --gt-chgcar "$SCF/CHGCAR" --out "$RUN/CHGCAR" --aug ); fi
sed -E '/^[[:space:]]*(LMAXMIX)[[:space:]]*=/Id' "$REV/runs/ml_scf_s43_aug/$NAME/INCAR" > "$RUN/INCAR"; printf '\nLMAXMIX = 4\n' >> "$RUN/INCAR"
grep -q -E "^[[:space:]]*ICHARG[[:space:]]*=[[:space:]]*1[[:space:]]*(#.*)?$" "$RUN/INCAR" || { echo "INCAR does not have ICHARG = 1"; exit 1; }
cd "$RUN"
module purge; module load ${VASP_MODULES:-vasp/6.4.3}   # set VASP_MODULES for your cluster
export OMP_NUM_THREADS=1 SRUN_CPUS_PER_TASK=1 SLURM_MPI_TYPE=pmix_v5
srun vasp_std > vasp.log 2>&1 || true
# VASP 6.4.3 sometimes crashes in the post-SCF force/stress stage AFTER the SCF has converged; the iteration count is then still valid.
LOOPS=$(grep -c 'LOOP:' OUTCAR || true); CONV=$(grep -c 'aborting loop because EDIFF is reached' OUTCAR || true)
[ "$CONV" -ge 1 ] || { echo "SCF did not converge"; tail -20 vasp.log; exit 1; }
{ echo "name $NAME"; echo "mode $WHICH"; echo "loops $LOOPS"; echo "loops_cold_lmaxmix4 $(grep -cE '^(DAV|RMM)' "$SCF/OSZICAR")"
  echo "E_last_scf_step $(grep -E '^(DAV|RMM)' OSZICAR | tail -1 | awk '{print $3}')"; echo "E_last_scf_step_cold $(grep -E '^(DAV|RMM)' "$SCF/OSZICAR" | tail -1 | awk '{print $3}')"
  echo "elapsed_s $(grep -h 'Elapsed time' OUTCAR | awk '{print $4}')"; } > RESULT.txt
cat RESULT.txt
rm -f CHGCAR CHG WAVECAR PROCAR LOCPOT DOSCAR vasprun.xml EIGENVAL XDATCAR PCDAT REPORT vaspout.h5
