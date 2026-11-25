#!/usr/bin/env python3
"""Populate db/ with a gallery of fronts for widths 6..12.

Three profile families per width: uniform (integer), ramp (real,
monotone, strict tail) and a seeded random rational profile.  Both the
exact and the budget front are computed and stored; a per-point fallback
timeout keeps hard points from stalling the run (they are stored open,
with their certified bracket).

    .venv/bin/python scripts/generate_gallery.py [--db db]
"""
from __future__ import annotations

import argparse
import random
import time
from fractions import Fraction

import fronts


def profiles_for(n: int) -> dict[str, list[Fraction]]:
    rng = random.Random(20261125 + n)
    return {
        "uniform": [Fraction(0)] * n,
        "ramp": [Fraction(i, 2) for i in range(n)],
        "random": [Fraction(rng.randint(0, 6), rng.choice([1, 2]))
                   for _ in range(n)],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="db")
    parser.add_argument("--widths", default="6-12",
                        help="inclusive range, e.g. 6-12 or 8")
    args = parser.parse_args()
    if "-" in args.widths:
        lo, hi = (int(x) for x in args.widths.split("-"))
    else:
        lo = hi = int(args.widths)

    store = fronts.FrontStore(args.db)
    for n in range(lo, hi + 1):
        timeout_s = 5.0 if n <= 9 else 15.0
        for name, a in profiles_for(n).items():
            for kind in ("exact", "budget"):
                if store.has(a, kind):
                    print(f"n={n:2d} {name:8s} {kind:6s} cached", flush=True)
                    continue
                t0 = time.perf_counter()
                front = store.get_or_build(a, kind, timeout_s=timeout_s)
                dt = time.perf_counter() - t0
                open_pts = sum(1 for p in front.points if not p.certified)
                print(f"n={n:2d} {name:8s} {kind:6s} "
                      f"points={len(front.points):2d} open={open_pts} "
                      f"complete={front.complete} {dt:6.1f}s", flush=True)


if __name__ == "__main__":
    main()
