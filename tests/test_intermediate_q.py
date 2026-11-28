"""Intermediate-zone q-hypothesis constructor: ground-truth regression.

Values verified against exhaustive network enumeration (the pilot and
zonal certificates datasets, N=6..8).
"""
from fractions import Fraction

from fronts.constructors.intermediate_q import intermediate_q_points
from fronts.cellmap.model import evaluate_rows


def test_known_half_matches_exhaustive():
    a = (Fraction(1, 2), Fraction(0), Fraction(0), Fraction(1),
         Fraction(1, 3), Fraction(0))
    pts = intermediate_q_points(a, with_witnesses=True)
    got = {p.D: p for p in pts}
    assert set(got) == {Fraction(5), Fraction(16, 3)}
    assert got[Fraction(5)].size == 6          # exhaustive s_=(5) = 6
    assert got[Fraction(16, 3)].size == 9      # exhaustive s_=(16/3) = 9
    for p in pts:
        assert not p.certified
        assert p.source.startswith("intermediate_q_hypothesis")
        assert p.mode == "exact"
        assert p.witness is not None
        cost, outputs, _ = evaluate_rows(list(p.witness),
                                         tuple(Fraction(x) for x in a))
        assert max(outputs) == p.D             # replay: exact delay
        assert cost == p.size                  # replay: optimal size


def test_dense_case_with_augmentation():
    # n6_real16_s4 profile (from the dense dataset), D=41/8:
    # s_= = 10 with K_T = 1 augmentation (five_cases_dump).
    a = (Fraction(3), Fraction(9, 16), Fraction(2), Fraction(1),
         Fraction(0), Fraction(9, 8))
    pts = intermediate_q_points(a, with_witnesses=True)
    got = {p.D: p for p in pts}
    d = Fraction(41, 8)
    assert d in got and got[d].size == 10
    cost, outputs, _ = evaluate_rows(list(got[d].witness),
                                     tuple(Fraction(x) for x in a))
    assert max(outputs) == d and cost == 10
    assert "+augmentation_search" in got[d].source


def test_no_lattice_points_returned():
    a = (Fraction(1, 2), Fraction(0), Fraction(0), Fraction(1),
         Fraction(1, 3), Fraction(0))
    pts = intermediate_q_points(a)
    lattice = {Fraction(9, 2), Fraction(11, 2)}
    assert not ({p.D for p in pts} & lattice)


def test_guard_on_large_n():
    import pytest
    a = tuple(Fraction(1, 2) for _ in range(16))
    with pytest.raises(ValueError):
        intermediate_q_points(a)
