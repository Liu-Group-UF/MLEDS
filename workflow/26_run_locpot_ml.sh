#!/bin/bash
# Planar-averaged electrostatic potential (LVHAR) of one slab from the GT density and from the trained model's density, both ICHARG=11
# (non-SCF, same INCAR as the GT SCF except ICHARG/LVHAR) -> SI Fig. S7. Task 0 = GT, task 1 = ML (s43, GT PAW occupancies).
# Submit: NAME=CuxO_Cu211_2x2xc_43 sbatch --array=0-1 26_run_locpot_ml.sh
#SBATCH --job-name=mleds_locpot
#SBATCH --output=slurm/%x.%A_%a.out
#SBATCH --error=slurm/%x.%A_%a.err
#SBATCH --time=04:00:00
#SBATCH --mem-per-cpu=2gb
#SBATCH --nodes=1
#SBATCH --ntasks=24
#SBATCH --distribution=cyclic:cyclic
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
set -eo pipefail
REPO="${MLEDS_ROOT:?export MLEDS_ROOT=<repository root>}"; REV="$REPO/workflow"
NAME=${NAME:?}; WHICH=$([ "$SLURM_ARRAY_TASK_ID" = 0 ] && echo gt || echo ml)
GTD="$REPO/dft_gt/$NAME"; RUN="$REV/runs/locpot_s43/${NAME}_$WHICH"; rm -rf "$RUN"; mkdir -p "$RUN"
for f in POSCAR POTCAR KPOINTS; do cp -f "$GTD/$f" "$RUN/$f"; done
module purge; module load conda; conda activate charge3net
if [ "$WHICH" = gt ]; then cp "$GTD/CHGCAR" "$RUN/CHGCAR"
else ( cd "$REV" && python 20_build_ml_chgcar.py --name "$NAME" --ml-npy "$REPO/evaluation_results/fullgrid_s43/cubes/$NAME.npy" --gt-chgcar "$GTD/CHGCAR" --out "$RUN/CHGCAR" --aug ); fi
sed -E '/^[[:space:]]*(ICHARG|LCHARG|LWAVE|ISTART|LVHAR|LVTOT)[[:space:]]*=/Id' "$GTD/INCAR" > "$RUN/INCAR"
printf '\nISTART = 0\nICHARG = 11\nLCHARG = .FALSE.\nLWAVE = .FALSE.\nLVHAR = .TRUE.\n' >> "$RUN/INCAR"
cd "$RUN"
module purge; module load ${VASP_MODULES:-vasp/6.4.3}   # set VASP_MODULES for your cluster (VASP 6.4.3, vasp_std)
export OMP_NUM_THREADS=1 SRUN_CPUS_PER_TASK=1 SLURM_MPI_TYPE=pmix_v5
srun vasp_std > vasp.log 2>&1 || true
grep -q "General timing" OUTCAR || { echo "VASP did not finish"; tail -20 vasp.log; exit 1; }
{ echo "name $NAME $WHICH"; grep -h "E-fermi" OUTCAR | tail -1; { grep -h "vacuum level" OUTCAR || true; } | tail -1; grep -h "free  energy   TOTEN" OUTCAR | tail -1; } > RESULT.txt
cat RESULT.txt
module purge; module load conda; conda activate charge3net
python "$REV/25_planar_potential.py" --locpot LOCPOT --save planar_potential.npz | tee -a RESULT.txt
rm -f CHGCAR CHG WAVECAR PROCAR LOCPOT DOSCAR vasprun.xml EIGENVAL XDATCAR PCDAT REPORT
