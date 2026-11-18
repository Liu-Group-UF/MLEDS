#!/usr/bin/env python3
"""Combine the leftover partial predictions (large grids are predicted in 10M-point pieces) of a sharded full-grid run
into cubes, after the in-job combine step failed on file names with underscores (fixed in src/utils/predictions.py).
Usage: python 14_combine_partials.py evaluation_results/fullgrid_TAG"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.utils.predictions import combine_partial_cubes  # noqa: E402

base = Path(sys.argv[1])
for shard in sorted(base.glob("shard*")):
    tmps = list(shard.glob("*/.tmp_cubes")) + list(shard.glob(".tmp_cubes"))
    for t in tmps:
        n0 = len(list((shard / "cubes").glob("*.npy")))
        combine_partial_cubes(t, shard / "cubes")
        print(f"{shard.name}: {n0} -> {len(list((shard / 'cubes').glob('*.npy')))} cubes (from {t})", flush=True)
