"""Dense-denominator extension of the tree-hypothesis exhaustive check.

Families from the overnight collection (intermediate_collection.py):
randq (num 0..20 / den 1..16), bellq (bell + den 3,4,7,9,16),
real16 (1/16 grid), at N = 6, 7, 8, several seeds per family.  Targets:
points with r > 0, the r = N-3 extreme, unreachable candidates inside
lattice gaps (checks 1-5 exactly as in tree_hypothesis.py).

    ulimit -v 8388608 && .venv/bin/python -u \
        experiments/eval/tree_hypothesis_dense.py
"""
from __future__ import annotations

import random
import time
from fractions import Fraction as Fr
from pathlib import Path

from tree_hypothesis import analyze_profile, write_report

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")


def profiles_for(n, rng):
    yield "randq", tuple(Fr(rng.randint(0, 20), rng.randint(1, 16))
                         for _ in range(n))
    yield "bellq", tuple(Fr(min(i, n - 1 - i, 4))
                         + Fr(rng.randint(0, 5), rng.choice([3, 4, 7, 9, 16]))
                         for i in range(n))
    yield "real16", tuple(Fr(rng.randint(0, 20), 16) if i % 2
                          else Fr(rng.randint(0, 4), 1)
                          for i in range(n))


def main():
    t_start = time.time()
    trees_by_n = {}
    reports = []
    rng = random.Random(20261205)
    for n in (8, 7, 6):                    # heavy first
        for seed in range(6):
            for fam, a in profiles_for(n, rng):
                name = f"n{n}_{fam}_s{seed}"
                recs, ncand = analyze_profile(name, a, trees_by_n)
                reports.extend(recs)
                nreach = sum(1 for r in recs if r["reachable"])
                n_rpos = sum(1 for r in recs if r["reachable"] and r["r"])
                print(f"{name}: cand={ncand} reach={nreach} r>0={n_rpos}",
                      flush=True)
    write_report(reports, t_start,
                 OUT / "tree_hypothesis_dense.jsonl",
                 OUT / "tree_report_dense.md")


if __name__ == "__main__":
    main()
