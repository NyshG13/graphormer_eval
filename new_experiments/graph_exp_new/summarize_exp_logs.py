"""Print mean±std of the 'BEST:' (and optional 'CS:') lines of {view}_s{seed}.log files."""

from __future__ import annotations

import argparse
import os
import re
import numpy as np

BEST = re.compile(r"BEST:\s+val\s+\S+\s+([0-9.]+)\s*\|\s*test\s+\S+\s+([0-9.]+)")
CS = re.compile(r"CS:\s+val Acc\s+([0-9.]+)\s*\|\s*test Acc\s+([0-9.]+)")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log_dir", required=True)
    p.add_argument("--views", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", required=True)
    p.add_argument("--title", default="")
    a = p.parse_args()

    f = lambda xs: f"{np.mean(xs):.4f}±{np.std(xs):.4f}" if xs else "--"
    print(f"\n=== {a.title} ===")
    print(f"{'view':<22} {'val Acc':>16} {'test Acc':>16} {'C&S val':>16} {'C&S test':>16} {'runs':>6}")
    for v in a.views:
        bv, bt, cv, ct = [], [], [], []
        for s in a.seeds:
            path = os.path.join(a.log_dir, f"{v}_s{s}.log")
            if not os.path.exists(path):
                continue
            txt = open(path, errors="replace").read()
            m, c = BEST.search(txt), CS.search(txt)
            if m:
                bv.append(float(m.group(1))); bt.append(float(m.group(2)))
            if c:
                cv.append(float(c.group(1))); ct.append(float(c.group(2)))
        print(f"{v:<22} {f(bv):>16} {f(bt):>16} {f(cv):>16} {f(ct):>16} {len(bv)}/{len(a.seeds):<4}")


if __name__ == "__main__":
    main()
