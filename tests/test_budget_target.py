"""Carried budget incumbents: sound early-exit target for the budget LP stage.

An exact witness at a smaller delay d <= D is budget-feasible at D, so its
cost is a valid CG early-exit target for the budget LP of the exact query
at D.  These tests pin the soundness contract: the final certified answer
must not depend on the target, whether it is optimal, too small, or absent.
"""
from __future__ import annotations

from fractions import Fraction

import fronts
from fronts.classify import classify

# the N=6 profile behind store record 90f91d0a585f8f8c (cross-checked by
# brute force over all 471 matrices); leaves six general-oracle delays
A6 = (Fraction(1, 2), 0, 0, 1, Fraction(1, 3), 0)


def _oracle_delays(a):
    """Spectrum delays not covered by the equality lattice / tail DP."""
    from fronts.build import equality_front, tail_front
    p = tuple(fronts.F(x) for x in a)
    covered = {pt.D for pt in equality_front(p) + tail_front(p)}
    return [d for d in classify(p).delays if d not in covered]


def test_budget_target_equivalence_with_carried_witness():
    a = tuple(fronts.F(x) for x in A6)
    delays = _oracle_delays(a)
    assert len(delays) >= 2, "fixture must leave general-oracle delays"
    # exact witness at the smallest such delay: budget-feasible at all
    # later delays, exactly what build_exact_front carries across
    first = fronts.certified_point(a, delays[0])
    assert first["rows"] is not None and first["cost"] != float("inf")
    for d in delays[1:]:
        base = fronts.certified_point(a, d)
        targ = fronts.certified_point(a, d, budget_target=first["cost"])
        assert targ["status"] == base["status"]
        assert targ["cost"] == base["cost"]
        # the target must never be reported as the exact answer unless
        # the witness-free certificate agrees with the baseline
        if base["status"] in ("certified_without_critical",
                              "certified_without_search"):
            assert targ["cost"] == base["cost"]


def test_budget_target_too_small_is_ignored():
    a = tuple(fronts.F(x) for x in A6)
    delays = _oracle_delays(a)
    d = delays[-1]
    base = fronts.certified_point(a, d)
    # a target below any feasible size cannot trigger the early exit and
    # must not change the answer
    targ = fronts.certified_point(a, d, budget_target=1)
    assert targ["status"] == base["status"]
    assert targ["cost"] == base["cost"]


def test_budget_target_early_exit_uses_budget_semantics():
    # when the target equals the true s_<= (D), the budget stage may stop
    # at its early-exit certificate; the exact answer still has to match
    # the no-target baseline
    a = tuple(fronts.F(x) for x in A6)
    delays = _oracle_delays(a)
    d = delays[-1]
    budget = fronts.certified_budget_point(a, d)
    assert budget["cost"] != float("inf")
    base = fronts.certified_point(a, d)
    targ = fronts.certified_point(a, d, budget_target=budget["cost"])
    assert targ["cost"] == base["cost"]
    assert targ["status"] == base["status"]
