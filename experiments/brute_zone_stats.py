#!/usr/bin/env python3
"""Brute-force zone statistics for small N.

Enumerate ALL valid prefix matrices (cellmap enumerator), sample random
profiles, and classify every matrix by where its (delay, size) lands:

  deficiency    -- D < D_eq            (Snir bound not attained)
  eq lattice    -- D_eq <= D <= D_ripple, size == f(a) - D (on the Snir line)
  eq interm.    -- D_eq <= D <= D_ripple, size >  f(a) - D (intermediate delay)
  strict tail   -- D > D_ripple

Reports the fraction of MATRICES in each class and the fraction of
ACHIEVABLE DELAYS (spectrum points) in each class, aggregated over
profiles.  n = 6 has 471 matrices, n = 7 has 9296, n = 8 has 332632.

    .venv/bin/python experiments/brute_zone_stats.py --n 6 --samples 500
"""
from __future__ import annotations

import argparse
import random
import time
from collections import Counter
from fractions import Fraction

from fronts import thresholds as th
from fronts.cellmap.enumerator import all_networks
from fronts.cellmap.model import evaluate_rows

FAMILIES = ("integer", "halves", "real4", "ramp", "late_one", "wd_shape")


def sample_profile(rng: random.Random, n: int, family: str):
    if family == "integer":
        return [Fraction(rng.randint(0, n)) for _ in range(n)]
    if family == "halves":
        return [Fraction(rng.randint(0, 2 * n), 2) for _ in range(n)]
    if family == "real4":
        return [Fraction(round(rng.uniform(0, n) * 10 ** 4), 10 ** 4)
                for _ in range(n)]
    if family == "ramp":
        return [Fraction(i, 2) for i in range(n)]
    if family == "late_one":
        return [Fraction(0)] * (n - 1) + [Fraction(rng.randint(1, n))]
    if family == "wd_shape":
        # Wallace/Dadda-like: step profile quantized to d_HA = 5/8 with
        # the characteristic "tent" shape -- column resolution times
        # rise to the middle columns (more partial products) and fall
        # back at the tail, plus d_pg on every column
        rise = [Fraction(5, 8)]
        v = 1
        peak = rng.randint(max(2, n // 3), n - 1)
        for i in range(1, n):
            if i <= peak:
                if rng.random() < 0.5:
                    v = min(v + rng.randint(0, 2), n)
            else:
                if rng.random() < 0.5:
                    v = max(v - rng.randint(0, 2), 1)
            rise.append(Fraction(5, 8) * v)
        return rise
    raise ValueError(family)


def classify(profile, nets):
    p = tuple(profile)
    zone = th.equality_zone(p, with_witnesses=False)
    d_eq, d_ripple, f = zone["D_eq"], zone["D_ripple"], zone["f"]
    mat = Counter()          # matrices per class
    delays = Counter()       # achievable delays per class
    for rows in nets:
        cost, outputs, _ = evaluate_rows(list(rows), p)
        D = max(outputs)
        if D > d_ripple:
            cls = "tail"
        elif D < d_eq:
            cls = "deficiency"
        elif cost == f - D:
            cls = "eq_lattice"
        else:
            cls = "eq_interm"
        mat[cls] += 1
        delays[(cls, D)] += 1
    delay_cls = Counter()
    for (cls, _), _ in delays.items():
        delay_cls[cls] += 1
    return mat, delay_cls


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--samples", type=int, default=500)
    ap.add_argument("--seed", type=int, default=6001)
    ap.add_argument("--families", default=",".join(FAMILIES),
                    help="comma-separated subset of "
                    + ",".join(FAMILIES))
    ap.add_argument("--profiles-json", default=None,
                    help="JSON file with an explicit list of profiles "
                         "([[\"5/8\",\"0\",...], ...]) to classify after "
                         "the sampled families")
    args = ap.parse_args()

    t0 = time.perf_counter()
    nets = all_networks(args.n)
    print(f"n={args.n}: {len(nets)} matrices enumerated "
          f"({time.perf_counter() - t0:.1f}s)", flush=True)

    rng = random.Random(args.seed)
    print(f"\n{'family':9s} {'profiles':>8} | "
          f"{'deficiency':>10} {'eq lattice':>10} {'eq interm':>10} "
          f"{'strict tail':>11}  (fraction of MATRICES)")
    for family in args.families.split(","):
        count = 1 if family in ("ramp",) else args.samples
        tot_m, tot_d = Counter(), Counter()
        t0 = time.perf_counter()
        for _ in range(count):
            a = sample_profile(rng, args.n, family)
            m, d = classify(a, nets)
            tot_m.update(m)
            tot_d.update(d)
        dt = time.perf_counter() - t0
        total = sum(tot_m.values())
        row = " ".join(f"{tot_m[c] / total:10.3f}" for c in
                       ("deficiency", "eq_lattice", "eq_interm", "tail"))
        print(f"{family:9s} {count:8d} | {row}  [{dt:.0f}s]", flush=True)
        dtot = sum(tot_d.values())
        drow = " ".join(f"{tot_d[c] / dtot:10.3f}" for c in
                        ("deficiency", "eq_lattice", "eq_interm", "tail"))
        print(f"{'':9s} {'':8s} | {drow}  (fraction of achievable DELAYS)")

    if args.profiles_json:
        import json
        data = json.load(open(args.profiles_json))
        print(f"\nexplicit profiles from {args.profiles_json}")
        for entry in data:
            name = entry.get("name", "?")
            a = [Fraction(x) for x in entry["profile"]]
            m, d = classify(a, nets)
            total = sum(m.values())
            row = " ".join(f"{m[c] / total:10.3f}" for c in
                           ("deficiency", "eq_lattice", "eq_interm", "tail"))
            dtot = sum(d.values())
            drow = " ".join(f"{d[c] / dtot:10.3f}" for c in
                            ("deficiency", "eq_lattice", "eq_interm", "tail"))
            print(f"{name:25s} | {row}")
            print(f"{'':25s} | {drow}  (DELAYS)")


if __name__ == "__main__":
    main()
