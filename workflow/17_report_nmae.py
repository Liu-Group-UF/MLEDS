#!/usr/bin/env python3
"""Summarize the per-structure NMAE of test_set_nmape.csv (columns: filename, nmape [percent]) by structure category.
Usage: python 17_report_nmae.py evaluation_results/<tag>/<job id>/test_set_nmape.csv"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py-scripts"))
from mleds_utils import structure_type  # noqa: E402

df = pd.read_csv(sys.argv[1])
df["category"] = df["filename"].map(lambda f: structure_type(Path(str(f)).stem))
g = df.groupby("category")["nmape"].agg(n="count", mean="mean", median="median", min="min", max="max")
print(f"{len(df)} test structures; NMAE (%) by category:\n")
print(g.to_string(float_format=lambda x: f"{x:8.4f}"))
print(f"\noverall: mean {df.nmape.mean():.4f}  median {df.nmape.median():.4f}  max {df.nmape.max():.4f}")
