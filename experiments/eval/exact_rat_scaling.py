"""Exact-rational quadrant scaling: certified build_exact_front ladder.

For N = 8, 12, 16, 20, 24 and the rational profile families used in the
N=64 table (head+1/2, bell+1/2, rand+1/2) measure wall time of the
CERTIFIED exact front (LP oracle for deficiency/intermediate, proven
lattice + proven rational tail), point counts, provenance breakdown and
open points.  Per-point LP timeout 30 s.

    ulimit -v 8388608 && .venv/bin/python -u \
        experiments/eval/exact_rat_scaling.py
"""
import json
import random
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

import sys
sys.path.insert(0, "/home/work/DSE/fronts/src")
from fronts.build import build_exact_front

OUT = Path("/home/work/DSE/fronts/experiments/eval/out")


def half(v):
    return Fraction(2 * v + 1, 2)


def profiles(n, rng):
    base = [rng.randint(0, 12) for _ in range(n)]
    head = tuple(sorted(base, reverse=True))
    c = (n - 1) / 2
    bell = tuple(int(12 * (1 - abs(i - c) / max(c, 1))) for i in range(n))
    rand = base
    return {
        "head_half": tuple(half(v) for v in head),
        "bell_half": tuple(half(v) for v in bell),
        "rand_half": tuple(half(v) for v in rand),
    }


def main():
    rng = random.Random(41)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in (8, 12, 16, 20, 24):
        for name, a in profiles(n, rng).items():
            t0 = time.monotonic()
            front = build_exact_front(a, timeout_s=30.0,
                                      with_witnesses=True)
            wall = time.monotonic() - t0
            pts = front.points
            prov = Counter(p.source for p in pts)
            opens = [p for p in pts if not p.certified]
            row = {
                "n": n, "profile": name, "wall_s": round(wall, 2),
                "points": len(pts),
                "witnessed": sum(1 for p in pts if p.witness is not None),
                "open": len(opens),
                "provenance": dict(prov),
                "open_detail": [(str(p.D), p.source) for p in opens][:8],
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
            (OUT / "exact_rat_scaling.json").write_text(
                json.dumps(rows, indent=1))
    print("BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
