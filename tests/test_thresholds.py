"""Threshold identities and brute-force checks (TODO item 1)."""
from __future__ import annotations

from fractions import Fraction
from itertools import product

import pytest

import fronts
from fronts.cellmap.enumerator import all_networks
from fronts.cellmap.model import evaluate_rows
from fronts.spectrum.critical_dp import Spectrum

PROFILES = [
    [0, 0, 0, 0],
    [0, Fraction(1, 2), 1, Fraction(3, 2)],
    [0, 0, Fraction(1, 2), 2, 1, 0, 3, Fraction(3, 2)],
    [2, 1, Fraction(1, 3), 0, 0],
    [Fraction(7, 3)],
    [1, 1],
]


@pytest.mark.parametrize("a", PROFILES, ids=lambda a: str(len(a)))
def test_threshold_identities(a):
    n = len(a)
    p = tuple(Fraction(x) for x in a)
    e = fronts.e_min(p)
    assert fronts.d_ripple(p) == n - 1 + e
    assert fronts.snir_f(p) == 2 * n - 2 + e
    assert fronts.d_max(p) == n - 1 + max(p)
    c = fronts.c_max(p)
    assert fronts.d_eq(p) + c == fronts.snir_f(p)
    assert n - 1 <= c <= max(0, 2 * n - 3)
    assert fronts.d_min(p) <= fronts.d_eq(p) <= fronts.d_ripple(p)
    assert fronts.d_min(p) == Spectrum(p).d_min


@pytest.mark.parametrize("n", [2, 3, 4])
def test_thresholds_against_brute_force(n):
    for values in product([0, Fraction(1, 2), 2], repeat=n):
        nets = all_networks(n)
        delays = set()
        for rows in nets:
            _, outputs, _ = evaluate_rows(list(rows), values)
            delays.add(max(outputs))
        assert fronts.d_min(values) == min(delays)
        assert fronts.d_max(values) == max(delays)
        assert set(fronts.achievable_delays(values)) == delays
