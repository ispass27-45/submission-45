#!/usr/bin/env python3
import csv
import os
import statistics
import sys

out, label = sys.argv[1:3]
per_op = {}
with open(os.path.join(out, "times.tsv")) as f:
    for row in csv.DictReader(f, delimiter="\t"):
        per_op.setdefault(row["phase"], []).append(float(row["seconds"]) / int(row["ops"]) * 1e3)
units = {"train": "ms/iteration", "infer": "ms/ciphertext"}
print(f"{label:10}", "  ".join(f"{phase} {statistics.median(t):7.2f} {units[phase]}" for phase, t in per_op.items()))
