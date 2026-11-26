"""One-pass Pareto enumeration vs per-point search (differential)."""
from __future__ import annotations

from fractions import Fraction

from fronts.classify import classify
from fronts.fallback.pareto import pareto_enumeration
from fronts.fallback.search import cellmap_optimize

PROFILES = [
    [0, 0, Fraction(1, 2), 2],
    [1, Fraction(1, 2), 0, Fraction(3, 2)],
    [0, 0, 0, Fraction(1, 2), 2],
    (Fraction(1, 2), 0, 0, 1, Fraction(1, 3), 0),
    [0, Fraction(1, 2), 1, 0, Fraction(3, 2), 2],
]


def test_pareto_map_matches_per_point_exact():
    for a in PROFILES:
        res = pareto_enumeration(a)
        assert res["complete"], (a, res["pruned"])
        spec = classify(a).delays
        assert set(res["map"]) == {str(d) for d in spec}, a
        for d in spec:
            cost, rows = res["map"][str(d)]
            rec = cellmap_optimize(a, d, exact=True)
            assert rec["status"] == "ok", (a, d, rec["status"])
            assert cost == rec["cost"], (a, d, cost, rec["cost"])
            # witness replays: exact delay, matching cost
            from fronts.cellmap.model import evaluate_rows
            c, outputs, _ = evaluate_rows(list(rows), a)
            assert c == cost and max(outputs) == d, (a, d)


def test_pareto_budget_prefix_is_budget_front():
    # prefix minima of the exact map equal the budget query per delay
    for a in PROFILES[:3]:
        res = pareto_enumeration(a)
        best = None
        for d in sorted(Fraction(x) for x in res["map"]):
            cur = res["map"][str(d)][0]
            best = cur if best is None else min(best, cur)
            rec = cellmap_optimize(a, d, exact=False)
            assert rec["cost"] == best, (a, d, rec["cost"], best)
