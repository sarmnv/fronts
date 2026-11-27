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


def test_integer_fast_path_matches_critical_dp():
    """Integer spectrum = all naturals [d_min, d_max] (PROVEN); the
    fast path must agree with the full critical DP everywhere."""
    from fronts.classify import integer_delays
    from fronts.spectrum.critical_dp import Spectrum
    from fronts import thresholds as th

    battery = [
        (0,) * 8,
        (4,) + (0,) * 11,
        (3, 0, 2, 1, 3, 0, 1, 2, 0, 3, 1, 2),
        (0, 1, 2, 3, 3, 2, 1, 0),
    ]
    for a in battery:
        a = tuple(Fraction(x) for x in a)
        fast = integer_delays(a)
        assert fast is not None
        spec = Spectrum(a)
        assert fast == spec.spectrum, a
        assert th.d_min(a) == spec.d_min, a       # scalar DP == critical DP
        zm_fast = fronts.classify(a)
        zm_dp = fronts.classify(a, spec=spec)
        assert zm_fast.delays == zm_dp.delays
        assert zm_fast.labels == zm_dp.labels
        assert zm_fast.residual == zm_dp.residual
    # rational profiles take the DP path
    assert integer_delays((Fraction(1, 2),) * 8) is None


def test_bitset_spectrum_matches_critical_dp():
    """classify's default spectrum path (bitset word-RAM DP) must agree
    with the critical-spectrum implementation on sets and residuals."""
    from fronts.classify import _spectrum_sets
    from fronts.spectrum.critical_dp import Spectrum

    battery = [
        [0, Fraction(1, 2), 1, Fraction(3, 2), 2],
        [0, 0, Fraction(1, 2), 2, 1, 0, 3, Fraction(3, 2)],
        [Fraction(1, 3), Fraction(2, 3), Fraction(1, 3), 0, 1],
        [0, Fraction(1, 2)] * 6,
        [3, 1, Fraction(1, 2), 0, 2, Fraction(5, 2), 1, 0],
    ]
    for a in battery:
        a = tuple(Fraction(x) for x in a)
        bs, delays_b, res_b = _spectrum_sets(a)
        sp, delays_s, res_s = _spectrum_sets(a, spec=Spectrum(a))
        assert delays_b == delays_s, a
        assert res_b == res_s, a
        assert bs.crit_spectrum == sp.spectrum, a
