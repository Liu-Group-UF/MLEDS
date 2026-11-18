#!/usr/bin/env python3
"""Verify the released train/validation/test split (data/mleds/split_v2.json, indices into filelist.txt) against the held-out rules of the study:
  * every structure is in exactly one subset and the subsets agree with structures.csv;
  * bare Cu(211) slabs and all Cu_xO-on-Cu(211) slabs are test-only;
  * CO-covered Cu(410) and Cu(711) slabs are test-only;
  * reactions 39-47 (IS/TS/FS) are test-only;
  * no bare or oxidised Cu(211) slab is in the validation set.
Prints the composition of each subset by category.  Exit code 1 if a rule is violated.
Usage: python 05_check_split.py [--root ..]"""
import argparse, json, re, sys
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent)); a = ap.parse_args()
D = Path(a.root) / "data/mleds"
names = [l.strip() for l in open(D / "filelist.txt") if l.strip()]
names = [Path(n).stem if n.endswith(".npy") else n for n in names]
sp = json.load(open(D / "split_v2.json")); st = pd.read_csv(D / "structures.csv").set_index("name")
sub = {"train": "train", "validation": "validation", "test": "test"}
where = {}
for k, idx in sp.items():
    for i in idx:
        assert i not in where, f"index {i} appears twice"; where[i] = k
ok = True
def fail(msg):
    global ok; ok = False; print("VIOLATION:", msg)
if sorted(where) != list(range(len(names))): fail("split does not cover every entry of filelist.txt exactly once")
ss = pd.Series({names[i]: k for i, k in where.items()})
if not (ss.reindex(st.index) == st.split).all(): fail("split_v2.json disagrees with structures.csv")
rules = {
    "bare Cu(211)": lambda n: n.startswith("Cu211_") and st.category[n] == "Cu Metal Surface",
    "Cu_xO on Cu(211)": lambda n: n.startswith("CuxO_Cu211"),
    "CO-covered Cu(410)": lambda n: n.startswith("Cu410_"),
    "CO-covered Cu(711)": lambda n: n.startswith("Cu711_"),
    "reactions 39-47": lambda n: (m := re.match(r"Reaction_(\d+)", n)) is not None and 39 <= int(m.group(1)) <= 47,
}
for label, f in rules.items():
    sel = [n for n in ss.index if f(n)]
    bad = [n for n in sel if ss[n] != "test"]
    print(f"{label:22s} {len(sel):4d} structures, {len(sel) - len(bad):4d} in test" + ("" if not bad else f"  <-- {len(bad)} NOT in test"))
    if bad: fail(f"{label}: {bad[:5]}")
val_211 = [n for n in ss[ss == "validation"].index if (n.startswith("Cu211_") and st.category[n] == "Cu Metal Surface") or n.startswith("CuxO_Cu211")]
if val_211: fail(f"Cu(211) slabs in validation: {val_211}")
co211 = ss[[n for n in ss.index if n.startswith("Cu211_MCMC")]].value_counts().to_dict()
print("CO-covered Cu(211) frames (not held out by design):", co211)
print(pd.crosstab(st.category, st.split).reindex(columns=["train", "validation", "test"]).to_string())
print("ALL RULES SATISFIED" if ok else "RULES VIOLATED"); sys.exit(0 if ok else 1)
