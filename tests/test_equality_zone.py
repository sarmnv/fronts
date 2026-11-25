"""Regression tests for the optimized equality-zone automaton."""
from __future__ import annotations

from fractions import Fraction
from itertools import product

from fronts.cellmap.model import evaluate_rows
from fronts.zones import accelerations as c
from fronts.zones.equality_zone import compute_equality_zone


def check_zone(profile: tuple[Fraction, ...]) -> None:
    zone = compute_equality_zone(profile, with_witnesses=True)
    n = len(profile)
    f = c.snir_parameters(profile)["f"]

    assert zone["C_max"] + zone["D_eq"] == f
    assert n - 1 <= zone["C_max"] <= max(0, 2 * n - 3)
    assert zone["D_ripple"] == c.ripple_delay(profile)
    assert zone["D_eq"] <= zone["D_ripple"]

    chain = zone["chain"]
    assert len(chain) == zone["C_max"] - n + 2
    assert chain[0]["cost"] == zone["C_max"]
    assert chain[0]["delay"] == zone["D_eq"]
    assert chain[-1]["cost"] == n - 1
    assert chain[-1]["delay"] == zone["D_ripple"]

    for index, witness in enumerate(chain):
        assert witness["cost"] == zone["C_max"] - index
        assert witness["delay"] == zone["D_eq"] + index
        cost, outputs, _ = evaluate_rows(list(witness["rows"]), profile)
        assert cost == witness["cost"]
        assert max(outputs) == witness["delay"]
        assert cost + max(outputs) == f


def test_small_integer_profiles_exhaustively():
    for n in range(1, 7):
        for values in product(range(3), repeat=n):
            check_zone(tuple(Fraction(x) for x in values))


def test_rational_profile_regression():
    check_zone((Fraction(7, 2), 4, Fraction(5, 2), 1, Fraction(1, 2)))
