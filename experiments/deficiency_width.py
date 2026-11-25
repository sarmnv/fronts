#!/usr/bin/env python3
"""Width of the deficiency zone  w(a) = D_eq(a) - d_min(a)  over profile
families (no LP involved: Snir charge DP + equality-zone recursion).

For each width N and family we sample profiles and report how often the
deficiency zone is nonempty and how wide it gets.  A few extreme
profiles are printed verbatim.

    .venv/bin/python experiments/deficiency_width.py [--samples 200]
"""
from __future__ import annotations

import argparse
import random
import time
from fractions import Fraction

from fronts import thresholds as th


def families(n: int, rng: random.Random) -> dict[str, list[Fraction]]:
    return {
        # all arrivals equal: deficiency zone expected empty
        "uniform": [Fraction(0)] * n,
        # strict monotone ramp with half-step
        "ramp": [Fraction(i, 2) for i in range(n)],
        # random integer arrivals
        "rand_int": [Fraction(rng.randint(0, n)) for _ in range(n)],
        # random half-integer arrivals
        "rand_half": [Fraction(rng.randint(0, 2 * n), 2) for _ in range(n)],
        # few jumps on a zero background (threejump-like)
        "jumps": _jumps(n, rng),
        # nearly-uniform with a single late input
        "late_one": [Fraction(0)] * (n - 1) + [Fraction(rng.randint(1, n))],
    }


def _jumps(n: int, rng: random.Random) -> list[Fraction]:
    a = [Fraction(0)] * n
    for _ in range(3):
        a[rng.randrange(n)] = Fraction(rng.randint(1, n))
    return a


def width(a) -> tuple[Fraction, Fraction, Fraction]:
    d_min = th.d_min(a)
    d_eq = th.d_eq(a, method="direct")
    return d_min, d_eq, d_eq - d_min


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=200,
                    help="random profiles per (n, family)")
    ap.add_argument("--widths", default="8,16,24,32",
                    help="comma-separated N values")
    ap.add_argument("--csv", default=None,
                    help="dump raw per-profile widths (n,family,w) here")
    args = ap.parse_args()
    ns = [int(x) for x in args.widths.split(",")]
    csv_rows = []

    print(f"{'N':>3} {'family':9s} {'samples':>7} {'w>0':>5} "
          f"{'max w':>7} {'mean w (w>0)':>12}   extreme profile")
    for n in ns:
        rng = random.Random(20261125 + n)
        for name in ("uniform", "ramp", "rand_int", "rand_half",
                     "jumps", "late_one"):
            ws = []
            worst = None
            count = args.samples if name not in ("uniform", "ramp") else 1
            t0 = time.perf_counter()
            for _ in range(count):
                a = families(n, rng)[name]
                d_min, d_eq, w = width(a)
                ws.append(w)
                csv_rows.append((n, name, str(w)))
                if worst is None or w > worst[0]:
                    worst = (w, a, d_min, d_eq)
            dt = time.perf_counter() - t0
            pos = [w for w in ws if w > 0]
            mean = (sum(pos) / len(pos)) if pos else Fraction(0)
            extreme = ""
            if pos:
                w, a, d_min, d_eq = worst
                extreme = (f"a={tuple(str(x) for x in a)} "
                           f"d_min={d_min} D_eq={d_eq}")
            print(f"{n:3d} {name:9s} {count:7d} {len(pos):5d} "
                  f"{str(max(ws)):>7} {str(mean):>12}   {extreme}"
                  f"  [{dt:.1f}s]", flush=True)
    if args.csv:
        with open(args.csv, "w") as fh:
            fh.write("n,family,w\n")
            for row in csv_rows:
                fh.write(",".join(str(x) for x in row) + "\n")
        print(f"raw widths -> {args.csv} ({len(csv_rows)} rows)",
              flush=True)


if __name__ == "__main__":
    main()
