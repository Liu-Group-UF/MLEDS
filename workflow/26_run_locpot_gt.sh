#!/bin/bash
# SCF check of the work-function reference for one slab (the slab of Fig. 4d; read by 24_wf_scf_check_aggregate.py): planar-averaged electrostatic
# potential (LVHAR) of the SELF-CONSISTENT ground-truth density. Fig. 4c-d use the non-SCF reference of 24_run_wf_lvhar.sh. Re-converges the SCF from the GT CHGCAR (ICHARG=1, same INCAR as the
# GT SCF otherwise, + LVHAR). ML side stays runs/locpot_s43/NAME_ml (non-SCF on the ML density).
# Submit: NAME=CuxO_Cu211_2x2xc_43 sbatch 26_run_locpot_gt.sh
#SBATCH --job-name=mleds_locpot_gtscf
#SBATCH --output=slurm/%x.%j.out
#SBATCH --error=slurm/%x.%j.err
#SBATCH --time=06:00:00
#SBATCH --mem-per-cpu=3gb
#SBATCH --nodes=1
#SBATCH --ntasks=24
#SBATCH --distribution=cyclic:cyclic
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
set -eo pipefail
REPO="${MLEDS_ROOT:?export MLEDS_ROOT=<repository root>}"; REV="$REPO/workflow"
NAME=${NAME:?}
GTD="$REPO/dft_gt/$NAME"; RUN="$REV/runs/locpot_s43/${NAME}_gtscf"; rm -rf "$RUN"; mkdir -p "$RUN"
for f in POSCAR POTCAR KPOINTS CHGCAR; do cp -f "$GTD/$f" "$RUN/$f"; done
sed -E '/^[[:space:]]*(ICHARG|LCHARG|LWAVE|ISTART|LVHAR|LVTOT)[[:space:]]*=/Id' "$GTD/INCAR" > "$RUN/INCAR"
printf '\nISTART = 0\nICHARG = 1\nLCHARG = .FALSE.\nLWAVE = .FALSE.\nLVHAR = .TRUE.\n' >> "$RUN/INCAR"
cd "$RUN"
module purge; module load ${VASP_MODULES:-vasp/6.4.3}   # set VASP_MODULES for your cluster (VASP 6.4.3, vasp_std)
export OMP_NUM_THREADS=1 SRUN_CPUS_PER_TASK=1 SLURM_MPI_TYPE=pmix_v5
srun vasp_std > vasp.log 2>&1 || true
grep -q "General timing" OUTCAR || { echo "VASP did not finish"; tail -20 vasp.log; exit 1; }
{ echo "name $NAME gtscf"; grep -h "E-fermi" OUTCAR | tail -1; { grep -h "vacuum level" OUTCAR || true; } | tail -1; grep -h "free  energy   TOTEN" OUTCAR | tail -1; echo "loops $(grep -a -c 'LOOP:' OUTCAR)"; } > RESULT.txt
cat RESULT.txt
module purge; module load conda; conda activate charge3net
python "$REV/25_planar_potential.py" --locpot LOCPOT --save planar_potential.npz | tee -a RESULT.txt
rm -f CHGCAR CHG WAVECAR PROCAR LOCPOT DOSCAR vasprun.xml EIGENVAL XDATCAR PCDAT REPORT
