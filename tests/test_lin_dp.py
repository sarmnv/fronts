"""Integer Lin-DP (original algorithm) vs the real-rational extension."""
from __future__ import annotations

import json
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest

import fronts
from fronts.constructors.lin_dp import INF, LinSolver, lin_int_candidate
from fronts.constructors.real_lin import RealLinSolver, lin_candidate

DB = Path(__file__).resolve().parent.parent / "db"


def _real_budget(a, D, max_calls=1_000_000):
    solver = RealLinSolver(a, max_calls=max_calls)
    best = solver.solve(len(a), Fraction(D), (Fraction(D),), offset=0)
    return None if best >= 10 ** 9 else best


def test_int_vs_real_exhaustive_small():
    for n in range(2, 5):
        for values in product([0, 1, 2], repeat=n):
            a = [Fraction(v) for v in values]
            for D in range(fronts.d_min(a).__int__() if True else 0,
                           int(fronts.d_ripple(a)) + 1):
                int_c = lin_int_candidate(a, D, exact=False)
                real = _real_budget(a, D)
                if real is None:
                    assert int_c is None or int_c[0] is None
                    continue
                assert int_c is not None, (values, D)
                assert int_c[0] == real, (values, D, int_c[0], real)


def test_int_candidate_replays():
    a = [Fraction(0)] * 8
    cand = lin_int_candidate(a, 4, exact=True)
    assert cand is not None
    cost, rows = cand
    _, outputs, _ = fronts.evaluate_rows(list(rows), a)
    assert max(outputs) == 4 and cost == 10  # uniform N=8: s_<= (4) = 10


def test_fractional_rejected():
    with pytest.raises(ValueError):
        lin_int_candidate([Fraction(1, 2), 0], 2)
    with pytest.raises(ValueError):
        lin_int_candidate([0, 0], Fraction(3, 2))


def test_dispatch_integer_uses_int_solver():
    # целочисленный профиль: lin_candidate даёт тот же ответ, что и int-путь
    a = [Fraction(0)] * 6 + [Fraction(3)]
    for D in range(6, 10):
        assert lin_candidate(a, D) == lin_int_candidate(a, D)


@pytest.mark.skipif(not DB.exists(), reason="no db")
def test_int_lin_matches_certified_db():
    store = fronts.FrontStore(DB)
    checked = 0
    for e in store.list(integer=True):
        rec = json.loads((DB / e["file"]).read_text())
        a = [Fraction(x) for x in rec["profile"]]
        for p in rec["points"]:
            if not p["certified"] or p["size"] is None:
                continue
            D = Fraction(p["D"])
            if D.denominator != 1:
                continue
            cand = lin_int_candidate(a, D, max_calls=2_000_000)
            if cand is None:
                continue
            if rec["kind"] == "budget":
                assert cand[0] == p["size"], (e["file"], D)
            else:  # exact-запись: бюджет не хуже точного значения
                assert cand[0] <= p["size"], (e["file"], D)
            checked += 1
    assert checked > 50
