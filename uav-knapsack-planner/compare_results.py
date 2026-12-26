"""Checks a new run in results/ against reference_results/ (the run used in
the report). Timing columns are skipped, since times always vary a little.
Exit code 1 if any other value differs."""
import csv, glob, os, sys

TIMING = {"dp_s", "bf_s", "odp_ms"}
bad = 0
for ref in sorted(glob.glob("reference_results/*.csv")):
    new = os.path.join("results", os.path.basename(ref))
    if not os.path.exists(new):
        print(f"MISSING  {new}"); bad += 1; continue
    a, b = list(csv.DictReader(open(ref))), list(csv.DictReader(open(new)))
    diffs = [(i, k, x[k], y.get(k)) for i, (x, y) in enumerate(zip(a, b))
             for k in x if k not in TIMING and x[k] != y.get(k)]
    if len(a) != len(b):
        diffs.append(("rows", len(a), len(b), ""))
    print(f"{'OK  ' if not diffs else 'DIFF'}  {os.path.basename(ref)}: {len(a)} rows, {len(diffs)} differences")
    for d in diffs[:5]:
        print("      ", d)
    bad += bool(diffs)
sys.exit(1 if bad else 0)
