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
