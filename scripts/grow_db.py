#!/usr/bin/env python3
"""Grow db/ with exact+budget fronts of random N-bit profiles.

Two passes per profile: build with a small per-point timeout (open
points keep their certified brackets), then refine with a generous one.
Profiles are seeded, so runs are reproducible.  --profile halves gives
half-integer arrivals; --profile real4 gives genuinely real arrivals
(uniform in [0, 2n/3), rounded to 4 decimal places, i.e. denominator
10^4) -- the honest real-arrival case, much harder for the LP replay.

    .venv/bin/python scripts/grow_db.py --n 16 --count 20 --db db
"""
from __future__ import annotations

import argparse
import random
import time
from fractions import Fraction

import fronts


def make_profile(rng: random.Random, n: int, kind: str):
    if kind == "halves":
        return [Fraction(rng.randint(0, 2 * n // 3), 2) for _ in range(n)]
    if kind == "real4":
        return [Fraction(round(rng.uniform(0, 2 * n / 3) * 10 ** 4), 10 ** 4)
                for _ in range(n)]
    raise ValueError(kind)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="db")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--seed", type=int, default=160001)
    ap.add_argument("--profile", choices=["halves", "real4"],
                    default="halves")
    ap.add_argument("--build-timeout", type=float, default=15.0)
    ap.add_argument("--refine-timeout", type=float, default=300.0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    store = fronts.FrontStore(args.db)
    for i in range(args.count):
        a = make_profile(rng, args.n, args.profile)
        t0 = time.perf_counter()
        front = store.get_or_build(a, "exact",
                                   timeout_s=args.build_timeout)
        op = sum(1 for p in front.points if not p.certified)
        msg = (f"[{i + 1}/{args.count}] exact points={len(front.points)} "
               f"open={op}")
        if op:
            front, closed = store.refine(a, "exact",
                                         timeout_s=args.refine_timeout)
            op = sum(1 for p in front.points if not p.certified)
            msg += f" refined_closed={closed} open_left={op}"
        bud = store.get_or_build(a, "budget",
                                 timeout_s=args.build_timeout)
        bop = sum(1 for p in bud.points if not p.certified)
        dt = time.perf_counter() - t0
        print(f"{msg} budget_open={bop} complete={front.complete} "
              f"{dt:.0f}s  a={tuple(str(x) for x in a)}", flush=True)


if __name__ == "__main__":
    main()
