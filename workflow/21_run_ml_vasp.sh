#!/bin/bash
# VASP on the ML-predicted density of a test structure (511 test structures).
#   MODE=scf  : ICHARG=1 from the ML density (no augmentation occupancies, nothing from the GT but N_e) -> SCF step count, energy, WF
#   MODE=nscf : ICHARG=11 on the ML pseudo-density + GT SCF occupancies (paper's non-SCF protocol)      -> energy, forces, WF
# INCAR = the GT SCF INCAR with only ICHARG/LCHARG/LWAVE/ISTART changed, so DIPOL/LMAXMIX/EDIFF are identical to the reference
# (reference = dft_gt/NAME: cold-start SCF, step count, energy and forces in its OUTCAR).
# Output: runs/ml_${MODE}_${TAG}/NAME. Used in the paper (CUBES=../evaluation_results/fullgrid_s43/cubes, names: test_names.txt):
#   non-SCF energies/forces    MODE=nscf TAG=s43      -> runs/ml_nscf_s43       (read by 23, 24, 27, 61)
#   ML-start SCF (Fig. 5)      MODE=scf AUGSCF=1 TAG=s43_aug -> runs/ml_scf_s43_aug  (read by 22, 60, 61)
# Submit: CUBES=<dir> TAG=s43 MODE=nscf sbatch --array=0-510%60 21_run_ml_vasp.sh
#SBATCH --job-name=mleds_mlvasp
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
REPO="${MLEDS_ROOT:?export MLEDS_ROOT=<repository root>}"; REV="$REPO/workflow"
CUBES=${CUBES:?}; TAG=${TAG:?}; MODE=${MODE:?scf|nscf}
NAMES=${NAMES:-$REV/test_names.txt}
NAME=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$NAMES")
[ -z "$NAME" ] && { echo "no name for $SLURM_ARRAY_TASK_ID"; exit 1; }
GT="$REPO/dft_gt/$NAME"
RUN="$REV/runs/ml_${MODE}_${TAG}/$NAME"; rm -rf "$RUN"; mkdir -p "$RUN"
echo "=== $(date): $MODE $NAME ==="
for f in POSCAR POTCAR KPOINTS; do cp -f "$GT/$f" "$RUN/$f"; done
[ -s "$GT/CHGCAR" ] || { echo "GT CHGCAR missing"; exit 1; }
module purge; module load conda; conda activate charge3net
AUG=""; { [ "$MODE" = nscf ] || [ "${AUGSCF:-0}" = 1 ]; } && AUG="--aug"   # AUGSCF=1: SCF start WITH the GT PAW occupancies
( cd "$REV" && python 20_build_ml_chgcar.py --name "$NAME" --ml-npy "$CUBES/$NAME.npy" --gt-chgcar "$GT/CHGCAR" --out "$RUN/CHGCAR" $AUG )
if [ "$MODE" = scf ]; then IC=1; else IC=11; fi
sed -E '/^[[:space:]]*(ICHARG|LCHARG|LWAVE|ISTART)[[:space:]]*=/Id' "$GT/INCAR" > "$RUN/INCAR"
printf '\nISTART = 0\nICHARG = %s\nLCHARG = .FALSE.\nLWAVE = .FALSE.\n' "$IC" >> "$RUN/INCAR"
# optional parallelisation override (does not change the physics): PAR="NCORE = 4;KPAR = 2" replaces NCORE/NPAR/KPAR of the GT INCAR
if [ -n "${PAR:-}" ]; then sed -i -E "/^[[:space:]]*(NCORE|NPAR|KPAR)[[:space:]]*=/Id" "$RUN/INCAR"; echo "${PAR//;/$'\n'}" >> "$RUN/INCAR"; fi
cd "$RUN"
module purge; module load ${VASP_MODULES:-vasp/6.4.3}   # set VASP_MODULES for your cluster (VASP 6.4.3, vasp_std)
export OMP_NUM_THREADS=1 SRUN_CPUS_PER_TASK=1 SLURM_MPI_TYPE=pmix_v5
srun vasp_std > vasp.log 2>&1 || true
grep -q "General timing" OUTCAR || { echo "VASP did not finish"; tail -20 vasp.log; exit 1; }
LOOPS=$(grep -c "LOOP:" OUTCAR)
E=$(grep "free  energy   TOTEN" OUTCAR | tail -1 | awk '{print $5}')
{ echo "name $NAME"; echo "mode $MODE"; echo "loops $LOOPS"; echo "E_ml $E"
  echo "E_gt $(grep -h 'free  energy   TOTEN' "$GT/OUTCAR" | tail -1 | awk '{print $5}')"
  echo "loops_cold $(grep -c 'LOOP:' "$GT/OUTCAR")"
  { grep -h "vacuum level" OUTCAR || true; } | tail -1 | sed 's/^/vac_ml /'; { grep -h "vacuum level" "$GT/OUTCAR" || true; } | tail -1 | sed 's/^/vac_gt /'; } > RESULT.txt
cat RESULT.txt
# forces: keep the TOTAL-FORCE block for the analysis
awk '/TOTAL-FORCE/{f=1;c=0;next} f&&/-----/{c++; if(c==2){f=0}; next} f{print}' OUTCAR | tail -n "$(sed -n 7p POSCAR | awk '{s=0;for(i=1;i<=NF;i++)s+=$i;print s}')" > forces.dat
rm -f CHGCAR CHG WAVECAR PROCAR LOCPOT DOSCAR vasprun.xml EIGENVAL XDATCAR PCDAT REPORT
