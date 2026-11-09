#!/usr/bin/env python3
import argparse
import gzip
import os
import random
import struct
import urllib.request

MIRRORS = ["https://ossci-datasets.s3.amazonaws.com/mnist/", "https://storage.googleapis.com/cvdf-datasets/mnist/"]
FILES = [("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"), ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")]
KEEP = [r * 28 + c for r in range(0, 28, 2) for c in range(0, 28, 2)]

def fetch(out, name):
    path = os.path.join(out, "raw", name)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        for m in MIRRORS:
            try:
                urllib.request.urlretrieve(m + name, path + ".tmp")
                os.replace(path + ".tmp", path)
                break
            except OSError as e:
                print(f"{m}{name}: {e}")
        else:
            raise SystemExit(f"could not download {name}")
    return gzip.open(path).read()

def load(out, images, labels):
    img, lab = fetch(out, images), fetch(out, labels)
    magic, n, rows, cols = struct.unpack(">IIII", img[:16])
    assert magic == 2051 and rows == cols == 28 and struct.unpack(">II", lab[:8]) == (2049, n)
    for i in range(n):
        yield img[16 + i * 784:16 + (i + 1) * 784], lab[8 + i]

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    xs, ys = [], []
    for images, labels in FILES:
        for px, y in load(a.out, images, labels):
            if y in (3, 8):
                xs.append([px[k] for k in KEEP])
                ys.append(0.0 if y == 3 else 1.0)
    lo = [min(col) for col in zip(*xs)]
    hi = [max(col) for col in zip(*xs)]
    rows = [[0.2 * (v - l) / (h - l) if h > l else 0.0 for v, l, h in zip(x, lo, hi)] + [y] for x, y in zip(xs, ys)]
    random.Random(a.seed).shuffle(rows)
    cut = len(rows) * 4 // 5
    for name, part in (("mnist_train.csv", rows[:cut]), ("mnist_test.csv", rows[cut:])):
        with open(os.path.join(a.out, name), "w") as f:
            f.writelines(",".join(f"{v:.6g}" for v in r) + "\n" for r in part)

if __name__ == "__main__":
    main()
