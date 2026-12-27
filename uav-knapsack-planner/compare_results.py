"""Checks a new run against the reference run used in a report.
    python compare_results.py                                  # results/ vs reference_results/
    python compare_results.py results_v2 reference_results_v2  # lookahead experiments
Timing columns are skipped, since times always vary a little.
Exit code 1 if any other value differs."""
import csv, glob, os, sys

NEW, REF = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("results", "reference_results")
is_timing = lambda k: k in {"dp_s", "bf_s"} or "ms" in k.split("_")
bad = 0
for ref in sorted(glob.glob(os.path.join(REF, "*.csv"))):
    new = os.path.join(NEW, os.path.basename(ref))
    if not os.path.exists(new):
        print(f"MISSING  {new}"); bad += 1; continue
    a, b = list(csv.DictReader(open(ref))), list(csv.DictReader(open(new)))
    diffs = [(i, k, x[k], y.get(k)) for i, (x, y) in enumerate(zip(a, b))
             for k in x if not is_timing(k) and x[k] != y.get(k)]
    if len(a) != len(b):
        diffs.append(("rows", len(a), len(b), ""))
    print(f"{'OK  ' if not diffs else 'DIFF'}  {os.path.basename(ref)}: {len(a)} rows, {len(diffs)} differences")
    for d in diffs[:5]:
        print("      ", d)
    bad += bool(diffs)
sys.exit(1 if bad else 0)
