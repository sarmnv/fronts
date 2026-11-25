"""Zone markup checks (TODO items 2-3)."""
from __future__ import annotations

from fractions import Fraction
from itertools import product

import fronts


def check_zone_map(a) -> None:
    zm = fronts.classify(a)
    n = len(zm.profile)
    assert zm.complete, f"unresolved residual candidates: {zm.residual}"
    assert zm.d_min == min(zm.delays)
    lattice = set(zm.equality_lattice)
    assert len(zm.equality_lattice) == zm.c_max - n + 2
    assert zm.equality_lattice[0] == zm.d_eq
    assert zm.equality_lattice[-1] == zm.d_ripple
    # every lattice point is achievable and labelled "equality"
    assert lattice <= set(zm.delays)
    for d, label in zm.labels.items():
        if d < zm.d_eq:
            assert label == "deficiency"
        elif d > zm.d_ripple:
            assert label == "tail"
        elif d in lattice:
            assert label == "equality"
        else:
            assert label == "intermediate"
    # no delay below d_min or above d_max
    assert all(zm.d_min <= d <= zm.d_max for d in zm.delays)


def test_classify_battery():
    battery = [
        [0, 0, 0, 0, 0],
        [0, Fraction(1, 2), 1, Fraction(3, 2), 2],
        [0, 0, Fraction(1, 2), 2, 1, 0, 3, Fraction(3, 2)],
        [3, 0, 0, 0],
        [Fraction(1, 3), Fraction(2, 3), Fraction(1, 3), 0, 1],
    ]
    for a in battery:
        check_zone_map(a)


def test_classify_exhaustive_small():
    for n in range(2, 5):
        for values in product([0, Fraction(1, 2), 1], repeat=n):
            check_zone_map(list(values))


def test_witness_attains_delay():
    a = [0, 0, Fraction(1, 2), 2, 1, 0, 3, Fraction(3, 2)]
    for d in fronts.achievable_delays(a):
        rows = fronts.witness(a, d)
        _, outputs, _ = fronts.evaluate_rows(list(rows), a)
        assert max(outputs) == d
