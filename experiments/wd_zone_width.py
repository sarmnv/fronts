#!/usr/bin/env python3
"""Deficiency-zone width for Wallace/Dadda multiplier arrival profiles.

The compressor-tree generator lives in the prefix_fronts research repo
(src/multipliers/compressors.py); the profile a^T of the final 2n-bit
prefix adder is timed with the calibrated unit model
(d_FA = 1, d_HA = d_pg per PDK).  For each (n, tree, PDK) we report
d_min, D_eq and the deficiency width w = D_eq - d_min of the adder
profile -- no LP involved.

    .venv/bin/python experiments/wd_zone_width.py
"""
from __future__ import annotations

import sys
import time
from fractions import Fraction

sys.path.insert(0, "/home/work/DSE/prefix_fronts/src")
from multipliers.compressors import CompressorTree   # noqa: E402

from fronts import thresholds as th                  # noqa: E402

PDKS = {
    # data/processed/calibration.json (prefix_fronts)
    "nangate45": {"d_HA": Fraction(5, 8)},
    "asap7": {"d_HA": Fraction(46, 47)},
}


def main() -> None:
    print(f"{'n':>3} {'adder N':>7} {'tree':8s} {'PDK':10s} "
          f"{'d_min':>7} {'D_eq':>7} {'w':>5}  {'C_max':>5}  time")
    for n in (4, 8, 16, 32):
        for kind in ("wallace", "dadda"):
            for pdk, c in PDKS.items():
                tree = CompressorTree(n, kind, d_FA=Fraction(1),
                                      d_HA=c["d_HA"], d_pg=c["d_HA"])
                a = tree.arrival_profile()
                t0 = time.perf_counter()
                zone = th.equality_zone(a, with_witnesses=False)
                d_min = th.d_min(a)
                dt = time.perf_counter() - t0
                w = zone["D_eq"] - d_min
                print(f"{n:3d} {2 * n:7d} {kind:8s} {pdk:10s} "
                      f"{str(d_min):>7} {str(zone['D_eq']):>7} {str(w):>5}"
                      f"  {zone['C_max']:5d}  {dt:5.1f}s", flush=True)


if __name__ == "__main__":
    main()
