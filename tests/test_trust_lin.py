"""Trusted Lin-DP fast path for integer budget fronts.

build_budget_front(trust_lin=True) accepts Lin-DP budget values as
certified (Lin's optimality theorem for integer budget fronts) with a
replay guard; it must agree value-for-value with the fully oracle-backed
build (trust_lin=False), and mark the affected points with
source="lin_dp_trusted" so provenance statistics stay honest.
"""
from __future__ import annotations

from fractions import Fraction

import fronts
from fronts.build import build_budget_front

PROFILES = [
    (2, 1, 0, 0),
    (0, 1, 1, 0, 0),
    (0, 2, 2, 0, 1),
    (0, 2, 2, 1, 1),
    (0, 2, 2, 1, 0, 1, 2, 0),
]


def test_trusted_path_matches_oracle():
    for a in PROFILES:
        t = build_budget_front(a, trust_lin=True)
        o = build_budget_front(a, trust_lin=False)
        assert t.complete and o.complete
        assert [(str(p.D), p.size) for p in t.points] == \
               [(str(p.D), p.size) for p in o.points]


def test_trusted_provenance_marked():
    any_trusted = False
    for a in PROFILES:
        t = build_budget_front(a, trust_lin=True)
        trusted = [p for p in t.points if p.source == "lin_dp_trusted"]
        any_trusted = any_trusted or bool(trusted)
        # every point left of D_eq on an integer profile goes through Lin
        d_eq = fronts.d_eq(tuple(fronts.F(x) for x in a))
        left = [p for p in t.points if p.D < d_eq]
        assert len(trusted) == len(left)
        assert all(p.witness is not None for p in trusted)
        # zone points keep their own provenance
        assert any(p.source == "equality_lattice" for p in t.points)
    assert any_trusted


def test_engineer_mode_uncertified_rational():
    # certify=False: sizes everywhere, deficiency points flagged
    # uncertified, lattice points stay certified
    a = (0, 0, 0, Fraction(1, 2), Fraction(3, 2))
    f = build_budget_front(a, certify=False)
    est = [p for p in f.points if p.source == "lin_real_estimate"]
    assert est and all(not p.certified for p in est)
    assert all(p.size is not None and p.witness is not None for p in est)
    assert any(p.source == "equality_lattice" and p.certified
               for p in f.points)
    # certified mode closes the same points with values agreeing
    g = build_budget_front(a, certify=True)
    em = {str(p.D): p.size for p in est}
    cm = {str(p.D): p.size for p in g.points if p.D in
          [Fraction(x) for x in em]}
    for d, v in em.items():
        assert cm[d] == v, (d, v, cm[d])


def test_engineer_mode_exact_integer():
    # exact integer quadrant: deficiency band = uncertified exact-Lin
    # estimates; lattice + tail stay certified
    a = (2, 1, 0, 0)
    f = fronts.build_exact_front(a, certify=False)
    est = [p for p in f.points if p.source == "lin_dp_exact_estimate"]
    assert est and all(not p.certified for p in est)
    assert any(p.source == "equality_lattice" and p.certified
               for p in f.points)
    g = fronts.build_exact_front(a, certify=True)
    em = {str(p.D): p.size for p in est}
    cm = {str(p.D): p.size for p in g.points}
    for d, v in em.items():
        assert cm[d] == v, (d, v, cm[d])


def test_engineer_mode_exact_rational():
    # exact rational quadrant: engineer mode gives uncertified real-Lin
    # estimates in the deficiency band; lattice stays certified
    a = (0, 0, 0, Fraction(1, 2), Fraction(3, 2))
    f = fronts.build_exact_front(a, certify=False)
    est = [p for p in f.points if p.source == "lin_real_exact_estimate"]
    assert est and all(not p.certified for p in est)
    assert all(p.witness is not None for p in est)
    assert any(p.source == "equality_lattice" and p.certified
               for p in f.points)
    g = fronts.build_exact_front(a, certify=True)
    em = {str(p.D): p.size for p in est}
    cm = {str(p.D): p.size for p in g.points}
    for d, v in em.items():
        assert cm[d] == v, (d, v, cm[d])
