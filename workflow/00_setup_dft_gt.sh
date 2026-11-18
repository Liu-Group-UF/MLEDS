#!/bin/bash
# Create dft_gt/NAME/{POSCAR,INCAR,KPOINTS,POTCAR} for every structure from the released inputs (data/dft_inputs/NAME).
# POTCAR files are licensed with VASP and are not distributed: set POTCAR_DIR to your potpaw_PBE directory
# (PAW_PBE Cu 22Jun2005, C 08Apr2002, O 08Apr2002, H 15Jun2001 were used). POTCARs are concatenated in POSCAR species order.
# Usage: MLEDS_ROOT=<repo root> POTCAR_DIR=/path/to/potpaw_PBE ./00_setup_dft_gt.sh [names_file]
set -euo pipefail
REPO="${MLEDS_ROOT:?export MLEDS_ROOT=<repository root>}"; POTCAR_DIR="${POTCAR_DIR:?set POTCAR_DIR}"
NAMES="${1:-$REPO/data/mleds/names.txt}"
while read -r NAME; do
  [ -z "$NAME" ] && continue
  D="$REPO/dft_gt/$NAME"; mkdir -p "$D"
  for f in POSCAR INCAR KPOINTS; do cp -n "$REPO/data/dft_inputs/$NAME/$f" "$D/$f"; done
  if [ ! -s "$D/POTCAR" ]; then
    : > "$D/POTCAR"
    for el in $(sed -n 6p "$D/POSCAR"); do cat "$POTCAR_DIR/$el/POTCAR" >> "$D/POTCAR"; done
  fi
done < "$NAMES"
echo "dft_gt ready for $(wc -l < "$NAMES") structures"
