"""Regression tests for the pushdown-summary equality-boundary solver."""
from __future__ import annotations

from fractions import Fraction
from itertools import product

from fronts.zones.equality_zone import compute_equality_zone
from fronts.zones.pushdown_zone import PushdownMembership


def assert_same_boundary(profile: tuple[Fraction, ...]) -> None:
    reference = compute_equality_zone(profile, with_witnesses=False)
    solver = PushdownMembership(profile)
    d_eq, c_max = solver.equality_boundary()
    assert (d_eq, c_max) == (reference["D_eq"], reference["C_max"])


def test_small_profiles_exhaustively():
    for n in range(1, 6):
        for values in product(range(3), repeat=n):
            assert_same_boundary(tuple(Fraction(x) for x in values))


def test_structured_widths_8_to_16():
    for n in range(8, 17):
        profiles = [
            (Fraction(0),) * n,
            (Fraction(3),) + (Fraction(0),) * (n - 1),
            (Fraction(0),) * (n - 1) + (Fraction(3),),
            tuple(Fraction(2 if i == 3 else 4 if i == 6 else 0)
                  for i in range(n)),
        ]
        for profile in profiles:
            assert_same_boundary(profile)


def test_rational_profile_regression():
    profile = (Fraction(7, 2), 1, 1, 0, Fraction(5, 2),
               Fraction(1, 2), 1, 2, 2, Fraction(7, 2), 1, Fraction(1, 2))
    assert_same_boundary(profile)
