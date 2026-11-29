"""r=0 witness constructor: known points, counterexample, integration."""
from fractions import Fraction

from fronts import build_exact_front
from fronts.cellmap.model import evaluate_rows
from fronts.constructors.witness_dp import r0_witness


def test_r0_witness_found_and_replays():
    # uniform half-ramp: every intermediate point follows ceil(f-D)
    a = tuple(Fraction(i, 2) for i in range(8))
    D = Fraction(6)
    w = r0_witness(a, D)
    assert w is not None
    rows, C = w
    cost, outputs, _ = evaluate_rows(list(rows), a)
    assert cost == C and max(outputs) == D


def test_counterexample_has_no_c_witness():
    # (3,2,1,1,3/2,3), D=11/2: certified s_=9 > C=8; the unique level-D
    # tree has K_T=1, so no size-C witness exists (report §8b)
    a = (Fraction(3), Fraction(2), Fraction(1), Fraction(1),
         Fraction(3, 2), Fraction(3))
    assert r0_witness(a, Fraction(11, 2)) is None


def test_build_exact_front_uses_tree_r0_source():
    a = tuple(Fraction(i, 2) for i in range(8))
    front = build_exact_front(a)
    inter = [p for p in front.points if p.source == "tree_r0_witness"]
    assert inter, "ожидались точки, закрытые r0-конструктором"
    for p in inter:
        assert p.certified
        assert p.status == "snir_lower_bound+canonical_replay"
        cost, outputs, _ = evaluate_rows(list(p.witness), a)
        assert cost == p.size and max(outputs) == p.D
    assert front.complete


def test_build_exact_front_frozen_point_falls_back():
    # замороженная точка не должна закрываться r0-конструктором,
    # но фронт остаётся сертифицированным через общий алгоритм
    a = (Fraction(3), Fraction(2), Fraction(1), Fraction(1),
         Fraction(3, 2), Fraction(3))
    front = build_exact_front(a)
    pt = next(p for p in front.points if p.D == Fraction(11, 2))
    assert pt.certified and pt.size == 9
    assert pt.source != "tree_r0_witness"
