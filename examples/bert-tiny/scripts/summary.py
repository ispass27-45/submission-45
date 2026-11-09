#!/usr/bin/env python3
import csv
import os
import statistics
import sys

out, label = sys.argv[1:3]
with open(os.path.join(out, "times.tsv")) as f:
    seconds = [float(row["seconds"]) for row in csv.DictReader(f, delimiter="\t") if row["phase"] == "infer"]
print(f"{label:6} infer {statistics.median(seconds):7.3f} s/sentence ({len(seconds)} timed)")
