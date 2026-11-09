#!/usr/bin/env python3
import argparse
import hashlib
import os
import tarfile
import urllib.request

MIRRORS = ["https://data.brainchip.com/dataset-mirror/cifar10/", "https://www.cs.toronto.edu/~kriz/"]
ARCHIVE = "cifar-10-binary.tar.gz"
MD5 = "c32a1d4ab5d03f1284b67883e8d87530"
FILES = [f"data_batch_{i}.bin" for i in range(1, 6)] + ["test_batch.bin"]

def download(archive):
    for mirror in MIRRORS:
        try:
            urllib.request.urlretrieve(mirror + ARCHIVE, archive + ".tmp")
        except OSError:
            continue
        with open(archive + ".tmp", "rb") as f:
            if hashlib.md5(f.read()).hexdigest() == MD5:
                os.replace(archive + ".tmp", archive)
                return
    raise SystemExit(f"no mirror served a valid {ARCHIVE}")

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    out = ap.parse_args().out
    os.makedirs(out, exist_ok=True)
    archive = os.path.join(out, ARCHIVE)
    if not os.path.exists(archive):
        download(archive)
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            name = os.path.basename(member.name)
            if name in FILES:
                with open(os.path.join(out, name), "wb") as f:
                    f.write(tar.extractfile(member).read())

if __name__ == "__main__":
    main()
