"""Certified front queries against brute force (TODO item 5)."""
from __future__ import annotations

import math
from fractions import Fraction

from fronts import (
    achievable_delays,
    budget_pareto_front,
    certified_budget_point,
    certified_point,
    exact_front,
)
from fronts.cellmap.enumerator import all_networks
from fronts.cellmap.model import evaluate_rows

PROFILES = [
    [0, 0, Fraction(1, 2), 2],
    [1, Fraction(1, 2), 0, Fraction(3, 2)],
    [0, 0, 0, Fraction(1, 2), 2],
]


def brute_front(a):
    """delay -> min size, over all valid networks."""
    best = {}
    for rows in all_networks(len(a)):
        cost, outputs, _ = evaluate_rows(list(rows), a)
        d = max(outputs)
        if d not in best or cost < best[d]:
            best[d] = cost
    return best


def test_exact_front_matches_brute_force():
    for a in PROFILES:
        ref = brute_front(a)
        result = exact_front(a)
        assert [Fraction(d) for d in result["spectrum"]] == sorted(ref)
        for rec in result["points"]:
            d = Fraction(rec["D"])
            assert rec["status"] in {
                "certified_without_critical",
                "certified_without_search",
                "exact_fallback",
            }
            assert rec["cost"] == ref[d], (a, d, rec["cost"], ref[d])
            # budget column = prefix minima of the exact column
        costs = [rec["cost"] for rec in result["points"]]
        budgets = [rec["budget"] for rec in result["points"]]
        for i in range(len(costs)):
            assert budgets[i] == min(costs[i:])


def test_certified_points_match_brute_force():
    for a in PROFILES:
        ref = brute_front(a)
        delays = achievable_delays(a)
        for d in delays:
            rec = certified_point(a, d)
            assert rec["cost"] == ref[d]
            # budget query: min size over delays <= d
            b = min(c for dd, c in ref.items() if dd <= d)
            rec_b = certified_budget_point(a, d)
            assert rec_b["cost"] == b
        # infeasible exact delay below d_min
        low = certified_point(a, min(delays) - 1, use_fallback=False)
        assert math.isinf(low["cost"]) or low["status"] in {"infeasible", "open"}


def test_budget_pareto_front_consistency():
    for a in PROFILES:
        ref = brute_front(a)
        result = budget_pareto_front(a)
        points = {Fraction(p["D"]): p["s"] for p in result["points"]
                  if not p.get("infeasible")}
        # prefix minima over the reference exact front
        best = math.inf
        expected = {}
        for d in sorted(ref):
            best = min(best, ref[d])
            expected[d] = best
        covered = {d: s for d, s in points.items()}
        for d, s in covered.items():
            assert s == expected[d]
        # breakpoints of the expected step function are all present
        prev = math.inf
        for d in sorted(expected):
            if expected[d] < prev:
                assert d in covered
                prev = expected[d]
