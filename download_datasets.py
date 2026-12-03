#!/usr/bin/env python3
"""Download the NASA MDP datasets (CM1, JM1, KC1, PC1, MC2) as .arff files.

Source: the NASA MDP "original" data mirrored at
https://github.com/klainfo/NASADefectDataset (OriginalData/MDP).

Usage:  python download_datasets.py [--out data/raw] [--datasets CM1 KC1 ...]
"""

import os
import argparse
import urllib.request

BASE = "https://raw.githubusercontent.com/klainfo/NASADefectDataset/master/OriginalData/MDP"
DEFAULT = ["CM1", "JM1", "KC1", "PC1", "MC2"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join("data", "raw"))
    p.add_argument("--datasets", nargs="+", default=DEFAULT)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for ds in a.datasets:
        dst = os.path.join(a.out, f"{ds.lower()}.arff")
        if os.path.exists(dst) and not a.force:
            print(f"  {ds}: exists ({dst})")
            continue
        url = f"{BASE}/{ds.upper()}.arff"
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
        with open(dst, "wb") as f:
            f.write(data)
        print(f"  {ds}: {len(data):,} bytes -> {dst}")


if __name__ == "__main__":
    main()
