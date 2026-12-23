#!/bin/bash
# Ground-truth SCF (cold start from atomic charges) of one structure listed in $NAMES, then conversion of the CHGCAR to the
# training format (data/mleds/NAME.npy + NAME_atoms.pkl). Slabs must have been centred beforehand (01_prepare_slab.py;
# the released data/dft_inputs POSCARs already are), so that DIPOL = 0.5 0.5 0.5 is the centre of charge.
# Settings come from dft_gt/NAME/INCAR: PBE, ENCUT 450 eV, DFT-D3 (IVDW = 11), EDIFF 1e-6, dipole correction along z for slabs,
# LMAXMIX = 4 for the 712 re-centred slabs. Settings that differ between groups of structures are listed in configs/dft/README.md.
# Submit: NAMES=$MLEDS_ROOT/data/mleds/names.txt sbatch --array=0-1887%40 02_run_gt_scf.sh
#SBATCH --job-name=mleds_gt_scf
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
NAMES=${NAMES:-$REPO/data/mleds/names.txt}
NAME=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$NAMES"); [ -z "$NAME" ] && { echo "no name"; exit 1; }
RUN="$REPO/dft_gt/$NAME"; cd "$RUN"
for f in POSCAR INCAR KPOINTS POTCAR; do [ -s "$f" ] || { echo "missing $f (run 00_setup_dft_gt.sh)"; exit 1; }; done
module purge; module load ${VASP_MODULES:-vasp/6.4.3}   # set VASP_MODULES for your cluster; VASP 6.4.3 (vasp_std) was used
export OMP_NUM_THREADS=1 SRUN_CPUS_PER_TASK=1 SLURM_MPI_TYPE=pmix_v5
srun vasp_std > vasp.log 2>&1
grep -q "General timing" OUTCAR || { echo "VASP did not finish"; exit 1; }
module purge; module load conda; conda activate charge3net
OUT="$REPO/data/mleds"
( cd "$REPO" && python - "$NAME" "$RUN/CHGCAR" "$OUT" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, ".")
from scripts.convert_chgcar_to_pkl import convert
name, chg, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
convert(chg, out / f"{name}.npy", out / f"{name}_atoms.pkl", None, overwrite=True)
print("converted", name)
PY
)
{ echo "name $NAME"; echo "E $(grep -h 'free  energy   TOTEN' OUTCAR | tail -1 | awk '{print $5}')"; echo "loops $(grep -c 'LOOP:' OUTCAR)"; } > RESULT.txt
rm -f CHG WAVECAR PROCAR LOCPOT DOSCAR vasprun.xml   # CHGCAR and OUTCAR are kept: they are the references of every later stage
cat RESULT.txt
