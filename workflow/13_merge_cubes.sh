#!/bin/bash
# Collect the shard cubes into evaluation_results/fullgrid_TAG/cubes (symlinks) and check that all 511 test structures are present.
# Run:  TAG=s43 bash 13_merge_cubes.sh
set -eo pipefail
cd "${MLEDS_ROOT:?export MLEDS_ROOT=<repository root>}"
B=evaluation_results/fullgrid_${TAG:?tag}
rm -rf $B/cubes; mkdir -p $B/cubes
for f in $B/shard*/cubes/*.npy; do ln -s "$(readlink -f $f)" $B/cubes/$(basename $f); done
n=$(ls $B/cubes | wc -l); echo "merged $n cubes"
[ "$n" = 511 ] || { echo "expected 511"; exit 1; }
