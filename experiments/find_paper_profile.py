#!/usr/bin/env python3
"""Search for a paper-worthy N=16 profile: all three zones present and
a rich set of intermediate equality-zone points.

Cheap filter first (classify only, no LP): score profiles by
  n_deficiency >= 2, n_equality >= 3, n_intermediate >= 2, n_tail >= 2,
prefer small denominators and a moderate arrival spread.  The top
candidates are then built into exact fronts (per-point timeout) and
rendered for visual inspection.

    .venv/bin/python experiments/find_paper_profile.py [--samples 1500]
"""
from __future__ import annotations

import argparse
import random
import time
from fractions import Fraction

import fronts
from fronts.classify import classify


def sample_profile(rng: random.Random) -> tuple[Fraction, ...] | None:
    """Mixed families aimed at zone richness."""
    kind = rng.choice(["halves", "late_tail", "ramp_jitter", "blocks"])
    n = 16
    if kind == "halves":
        a = [Fraction(rng.randint(0, 10), 2) for _ in range(n)]
    elif kind == "late_tail":
        # moderate body + one large late arrival -> long strict tail
        a = [Fraction(rng.randint(0, 6), 2) for _ in range(n)]
        v = rng.randint(10, 15)
        a[v] = Fraction(rng.randint(6, 16), 2)
    elif kind == "ramp_jitter":
        a = [Fraction(i, 4) + Fraction(rng.randint(-2, 2), 4)
             for i in range(n)]
        a = [max(x, Fraction(0)) for x in a]
    else:  # blocks: zeros, mid block, high late block
        cut1, cut2 = sorted(rng.sample(range(3, 14), 2))
        lo, mid, hi = (Fraction(rng.randint(0, 2)),
                       Fraction(rng.randint(2, 8), 2),
                       Fraction(rng.randint(8, 24), 2))
        a = [lo] * cut1 + [mid] * (cut2 - cut1) + [hi] * (n - cut2)
    return tuple(a)


def zones_of(a) -> dict | None:
    try:
        zm = classify(a)
    except Exception:
        return None
    return {
        "zm": zm,
        "def": zm.of_zone("deficiency"),
        "eq": zm.of_zone("equality"),
        "int": zm.of_zone("intermediate"),
        "tail": zm.of_zone("tail"),
    }


def score(z: dict) -> tuple:
    n_def, n_eq, n_int, n_tail = (len(z[k]) for k in ("def", "eq", "int", "tail"))
    zones_hit = (n_def >= 2) + (n_eq >= 3) + (n_int >= 2) + (n_tail >= 2)
    return (zones_hit, min(n_int, 6), min(n_def, 5), min(n_tail, 6),
            min(n_eq, 8))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=1500)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261125)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    best = []
    t0 = time.perf_counter()
    for i in range(args.samples):
        a = sample_profile(rng)
        z = zones_of(a)
        if z is None:
            continue
        s = score(z)
        if s[0] >= 3:
            best.append((s, a, z))
    best.sort(key=lambda t: t[0], reverse=True)
    print(f"scanned {args.samples} profiles in "
          f"{time.perf_counter() - t0:.0f}s, {len(best)} with >=3 zones",
          flush=True)

    seen = set()
    shown = 0
    for s, a, z in best:
        key = tuple(a)
        if key in seen:
            continue
        seen.add(key)
        zm = z["zm"]
        print(f"\nscore={s}  d_min={zm.d_min} D_eq={zm.d_eq} "
              f"d_ripple={zm.d_ripple} d_max={zm.d_max} C_max={zm.c_max}")
        print(f"  a = {tuple(str(x) for x in a)}")
        print(f"  deficiency ({len(z['def'])}): "
              f"{[str(d) for d in z['def']]}")
        print(f"  equality   ({len(z['eq'])}): "
              f"{[str(d) for d in z['eq']]}")
        print(f"  intermediate ({len(z['int'])}): "
              f"{[str(d) for d in z['int']]}")
        print(f"  tail       ({len(z['tail'])}): "
              f"{[str(d) for d in z['tail']]}")
        shown += 1
        if shown >= args.top:
            break


if __name__ == "__main__":
    main()
