#!/bin/bash
# Oracle test for the seed-43 model: non-SCF (ICHARG=11, LVHAR) VASP on the ML density with the surface-normal dipole error removed (VARIANT=D)
# or the planar profile replaced (VARIANT=P). Same INCAR/protocol as the ML side of 24_run_wf_lvhar.sh; only the CHGCAR differs.
# Subset: oracle_names.txt (60 stratified slabs).  Output: runs/oracle${VARIANT}_s43/NAME  (nothing existing is overwritten).
# Submit: VARIANT=D sbatch --array=0-59%10 27_run_oracle.sh
#SBATCH --job-name=mleds_oracleD_new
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
VARIANT=${VARIANT:-D}; CUBES=$REPO/evaluation_results/fullgrid_s43/cubes
NAME=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$REV/oracle_names.txt"); [ -z "$NAME" ] && { echo "no name"; exit 1; }
GTD="$REPO/dft_gt/$NAME"
SRC_INCAR="$REV/runs/ml_nscf_s43/$NAME/INCAR"; [ -s "$SRC_INCAR" ] || { echo "no source INCAR"; exit 1; }
RUN="$REV/runs/oracle${VARIANT}_s43/$NAME"; rm -rf "$RUN"; mkdir -p "$RUN"
echo "=== $(date): oracle$VARIANT $NAME (GT=$GTD) ==="
for f in POSCAR POTCAR KPOINTS; do cp -f "$GTD/$f" "$RUN/$f"; done
module purge; module load conda; conda activate charge3net
( cd "$REV" && python 27_build_oracle.py --name "$NAME" --ml-npy "$CUBES/$NAME.npy" --gt-chgcar "$GTD/CHGCAR" --out "$RUN/CHGCAR" --variant "$VARIANT" ) | tee "$RUN/build.log"
sed -E '/^[[:space:]]*(LVHAR|LVTOT)[[:space:]]*=/Id' "$SRC_INCAR" > "$RUN/INCAR"; printf '\nLVHAR = .TRUE.\n' >> "$RUN/INCAR"
grep -q -E "^[[:space:]]*ICHARG[[:space:]]*=[[:space:]]*11" "$RUN/INCAR" || { echo "INCAR is not ICHARG=11"; exit 1; }
cd "$RUN"
module purge; module load ${VASP_MODULES:-vasp/6.4.3}   # set VASP_MODULES for your cluster
export OMP_NUM_THREADS=1 SRUN_CPUS_PER_TASK=1 SLURM_MPI_TYPE=pmix_v5
srun vasp_std > vasp.log 2>&1 || true
grep -q "General timing" OUTCAR || { echo "VASP did not finish"; tail -20 vasp.log; exit 1; }
{ echo "name $NAME oracle$VARIANT"; grep -h "E-fermi" OUTCAR | tail -1; { grep -h "vacuum level" OUTCAR || true; } | tail -1; grep -h "free  energy   TOTEN" OUTCAR | tail -1; echo "elapsed_s $(grep -h 'Elapsed time' OUTCAR | awk '{print $4}')"; } > RESULT.txt
cat RESULT.txt
module purge; module load conda; conda activate charge3net
python "$REV/25_planar_potential.py" --locpot LOCPOT --save planar_potential.npz | tee -a RESULT.txt
rm -f CHGCAR CHG WAVECAR PROCAR LOCPOT DOSCAR vasprun.xml EIGENVAL XDATCAR PCDAT REPORT vaspout.h5
