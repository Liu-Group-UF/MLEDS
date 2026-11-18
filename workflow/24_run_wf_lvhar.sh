#!/bin/bash
# Work functions with a well-defined vacuum level: non-SCF (ICHARG=11) VASP runs WITH LVHAR=.TRUE. (Hartree + ionic potential; no exchange-correlation
# contamination from the vacuum density tail) on BOTH the ground-truth density and the seed-43 model's density (s43, GT PAW occupancies, --aug),
# for the 482 non-bulk test slabs (wf_slab_names.txt).  Array index i -> slab i/2 ; i even = GT, i odd = ML.
# INCAR = the INCAR of the existing ML non-SCF run of that slab (runs/ml_nscf_s43/NAME/INCAR: GT INCAR + ICHARG=11, incl. any NCORE/KPAR override) + LVHAR.
# Output goes to its own folder runs/wf_lvhar_s43/NAME/{gt,ml}; no existing run directory is read-write touched (only read).
# Submit: sbatch --array=0-963%50 24_run_wf_lvhar.sh        
#SBATCH --job-name=mleds_wflvhar
#SBATCH --output=slurm/%x.%A_%a.out
#SBATCH --error=slurm/%x.%A_%a.err
#SBATCH --time=04:00:00
#SBATCH --mem-per-cpu=6gb
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --distribution=cyclic:cyclic
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
set -eo pipefail
ulimit -c 0   # no core dumps: crashed VASP ranks wrote ~3 GB each
REPO="${MLEDS_ROOT:?export MLEDS_ROOT=<repository root>}"; REV="$REPO/workflow"
NAMES=${NAMES:-$REV/wf_slab_names.txt}; CUBES=$REPO/evaluation_results/fullgrid_s43/cubes
I=$SLURM_ARRAY_TASK_ID; NAME=$(sed -n "$((I / 2 + 1))p" "$NAMES"); WHICH=$([ $((I % 2)) = 0 ] && echo gt || echo ml)
[ -z "$NAME" ] && { echo "no name for $I"; exit 1; }
GTD="$REPO/dft_gt/$NAME"
SRC_INCAR="$REV/runs/ml_nscf_s43/$NAME/INCAR"; [ -s "$SRC_INCAR" ] || { echo "no source INCAR"; exit 1; }
RUN="$REV/runs/wf_lvhar_s43/$NAME/$WHICH"; rm -rf "$RUN"; mkdir -p "$RUN"
echo "=== $(date): $NAME $WHICH (GT=$GTD) ==="
for f in POSCAR POTCAR KPOINTS; do cp -f "$GTD/$f" "$RUN/$f"; done
module purge; module load conda; conda activate charge3net
if [ "$WHICH" = gt ]; then cp -f "$GTD/CHGCAR" "$RUN/CHGCAR"
else ( cd "$REV" && python 20_build_ml_chgcar.py --name "$NAME" --ml-npy "$CUBES/$NAME.npy" --gt-chgcar "$GTD/CHGCAR" --out "$RUN/CHGCAR" --aug ); fi
sed -E '/^[[:space:]]*(LVHAR|LVTOT)[[:space:]]*=/Id' "$SRC_INCAR" > "$RUN/INCAR"; printf '\nLVHAR = .TRUE.\n' >> "$RUN/INCAR"
grep -q -E "^[[:space:]]*ICHARG[[:space:]]*=[[:space:]]*11" "$RUN/INCAR" || { echo "INCAR is not ICHARG=11"; exit 1; }
cd "$RUN"
module purge; module load ${VASP_MODULES:-vasp/6.4.3}   # set VASP_MODULES for your cluster
export OMP_NUM_THREADS=1 SRUN_CPUS_PER_TASK=1 SLURM_MPI_TYPE=pmix_v5
srun vasp_std > vasp.log 2>&1 || true
grep -q "General timing" OUTCAR || { echo "VASP did not finish"; tail -20 vasp.log; exit 1; }
{ echo "name $NAME $WHICH"; grep -h "E-fermi" OUTCAR | tail -1; { grep -h "vacuum level" OUTCAR || true; } | tail -1; grep -h "free  energy   TOTEN" OUTCAR | tail -1; echo "elapsed_s $(grep -h 'Elapsed time' OUTCAR | awk '{print $4}')"; } > RESULT.txt
cat RESULT.txt
module purge; module load conda; conda activate charge3net
python "$REV/25_planar_potential.py" --locpot LOCPOT --save planar_potential.npz | tee -a RESULT.txt
rm -f CHGCAR CHG WAVECAR PROCAR LOCPOT DOSCAR vasprun.xml EIGENVAL XDATCAR PCDAT REPORT vaspout.h5
