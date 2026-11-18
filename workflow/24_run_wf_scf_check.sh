#!/bin/bash
# Check of the work-function reference: SCF (ICHARG=1 from the converged GT CHGCAR) with the same INCAR as the non-SCF GT reference of 24_run_wf_lvhar.sh
# (only ICHARG differs: 1 instead of 11), Hartree + ionic vacuum level.  Compare WF(SCF) with WF(non-SCF on the GT density).
# Submit: sbatch --array=0-15 24_run_wf_scf_check.sh      (names: wf_scf_check_names.txt)
#SBATCH --job-name=mleds_wfscfchk
#SBATCH --output=slurm/%x.%A_%a.out
#SBATCH --error=slurm/%x.%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --mem-per-cpu=3gb
#SBATCH --nodes=1
#SBATCH --ntasks=24
#SBATCH --distribution=cyclic:cyclic
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
set -eo pipefail
ulimit -c 0
REPO="${MLEDS_ROOT:?export MLEDS_ROOT=<repository root>}"; REV="$REPO/workflow"
NAME=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$REV/wf_scf_check_names.txt"); [ -z "$NAME" ] && exit 1
GT="$REPO/dft_gt/$NAME"
SRC="$REV/runs/wf_lvhar_s43/$NAME/gt"; [ -s "$SRC/INCAR" ] || { echo "no source INCAR"; exit 1; }
RUN="$REV/runs/wf_scf_check/$NAME"; rm -rf "$RUN"; mkdir -p "$RUN"
for f in POSCAR POTCAR KPOINTS CHGCAR; do cp -f "$GT/$f" "$RUN/$f"; done
sed -E '/^[[:space:]]*(ICHARG|ISTART|LCHARG|LWAVE)[[:space:]]*=/Id' "$SRC/INCAR" > "$RUN/INCAR"
printf '\nISTART = 0\nICHARG = 1\nLCHARG = .FALSE.\nLWAVE = .FALSE.\n' >> "$RUN/INCAR"
grep -qi "LVHAR" "$RUN/INCAR" || { echo "LVHAR missing"; exit 1; }
cd "$RUN"
module purge; module load ${VASP_MODULES:-vasp/6.4.3}   # set VASP_MODULES for your cluster
export OMP_NUM_THREADS=1 SRUN_CPUS_PER_TASK=1 SLURM_MPI_TYPE=pmix_v5
srun vasp_std > vasp.log 2>&1 || true
grep -q "General timing" OUTCAR || { echo "VASP did not finish"; tail -20 vasp.log; exit 1; }
{ echo "name $NAME scf"; grep -h "E-fermi" OUTCAR | tail -1; grep -h "free  energy   TOTEN" OUTCAR | tail -1; echo "loops $(grep -a -c 'LOOP:' OUTCAR)"; } > RESULT.txt
module purge; module load conda; conda activate charge3net
python "$REV/25_planar_potential.py" --locpot LOCPOT --save planar_potential.npz | tee -a RESULT.txt
rm -f CHGCAR CHG WAVECAR PROCAR LOCPOT DOSCAR vasprun.xml EIGENVAL XDATCAR PCDAT REPORT
