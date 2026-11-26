"""JIT (numba) DFS vs the pure-Python reference, case by case.

The numba kernel in fallback/_dfs_numba.py must mirror fallback/search.py
rule for rule; these differential tests are the guard.  They caught two
non-obvious bugs during development: the x == 0 row contributes a single
mandatory bit (cost accounting), and a vacuous env-var toggle that made
both "paths" run the same code.
"""
from __future__ import annotations

import os
import random
from fractions import Fraction

from fronts.fallback.search import cellmap_optimize

A6 = (Fraction(1, 2), 0, 0, 1, Fraction(1, 3), 0)

CASES = [
    (A6, Fraction(10, 3)),
    ([0, 0, Fraction(1, 2), 2], Fraction(3)),      # x=0 cost accounting
    ([0, 0, Fraction(1, 2), 2], Fraction(4)),
    ([0, 0, Fraction(1, 2), 2], Fraction(5)),
    ([0, 0, Fraction(1, 2), 2], Fraction(99, 10)),  # infeasible
    ([1, Fraction(1, 2), 0, Fraction(3, 2)], Fraction(3)),
    ([1, Fraction(1, 2), 0, Fraction(3, 2)], Fraction(11, 2)),
]


def _random_cases():
    rng = random.Random(7)
    for _ in range(10):
        n = rng.choice([4, 5, 6, 7])
        a = [Fraction(rng.choice([0, 1, 2]), rng.choice([1, 2]))
             for _ in range(n)]
        yield a, Fraction(rng.randint(2, 8))


def test_numba_matches_python_reference():
    for a, D in list(CASES) + list(_random_cases()):
        for exact in (True, False):
            os.environ["PREFIXGEN_DISABLE_NUMBA"] = "1"
            try:
                ref = cellmap_optimize(a, D, exact=exact)
            finally:
                os.environ.pop("PREFIXGEN_DISABLE_NUMBA", None)
            jit = cellmap_optimize(a, D, exact=exact)
            assert jit["cost"] == ref["cost"], (a, D, exact)
            assert jit["status"] == ref["status"], (a, D, exact)
            assert jit["rows"] == ref["rows"], (a, D, exact)
            assert jit["nodes"] == ref["nodes"], (a, D, exact)


def test_numba_upper_incumbent_matches():
    # upper witness (incumbent) path: both must return it certified
    a = [0, 0, Fraction(1, 2), 2]
    os.environ["PREFIXGEN_DISABLE_NUMBA"] = "1"
    try:
        rec = cellmap_optimize(a, Fraction(4), exact=True)
    finally:
        os.environ.pop("PREFIXGEN_DISABLE_NUMBA", None)
    upper = (rec["cost"], rec["rows"])
    os.environ["PREFIXGEN_DISABLE_NUMBA"] = "1"
    try:
        ref = cellmap_optimize(a, Fraction(4), exact=True, upper=upper)
    finally:
        os.environ.pop("PREFIXGEN_DISABLE_NUMBA", None)
    jit = cellmap_optimize(a, Fraction(4), exact=True, upper=upper)
    assert jit["cost"] == ref["cost"] == upper[0]
    assert jit["rows"] == ref["rows"] == upper[1]
