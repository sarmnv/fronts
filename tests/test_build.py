"""Special-case fronts, full-front assembly, store and plot (TODO 5-6)."""
from __future__ import annotations

import math
from fractions import Fraction

import pytest

import fronts
from fronts.cellmap.enumerator import all_networks
from fronts.cellmap.model import evaluate_rows

PROFILES = [
    [0, 0, Fraction(1, 2), 2],
    [1, Fraction(1, 2), 0, Fraction(3, 2)],
    [0, 0, 0, Fraction(1, 2), 2],
    [2, 0, 0, 1, Fraction(1, 2)],
]


def brute_front(a):
    best = {}
    for rows in all_networks(len(a)):
        cost, outputs, _ = evaluate_rows(list(rows), a)
        d = max(outputs)
        if d not in best or cost < best[d]:
            best[d] = cost
    return best


def test_equality_front_matches_oracle():
    for a in PROFILES:
        pts = fronts.equality_front(a)
        zm = fronts.classify(a)
        assert [p.D for p in pts] == zm.equality_lattice
        for p in pts:
            assert p.certified and p.source == "equality_lattice"
            assert p.size == zm.c_max - (p.D - zm.d_eq)
            ref = fronts.certified_point(a, p.D)
            assert ref["cost"] == p.size
            cost, outputs, _ = evaluate_rows(list(p.witness), a)
            assert max(outputs) == p.D and cost == p.size


def test_tail_front_matches_brute_force():
    for a in PROFILES:
        ref = brute_front(a)
        d_ripple = fronts.d_ripple(a)
        pts = fronts.tail_front(a)
        assert all(p.D > d_ripple for p in pts)
        assert all(p.certified and p.source == "tail_dp" for p in pts)
        for p in pts:
            assert ref.get(p.D) == p.size, (a, p.D, p.size, ref.get(p.D))
        # every achievable delay above d_ripple is present
        assert {d for d in ref if d > d_ripple} == {p.D for p in pts}


def test_build_exact_front_matches_brute_force():
    for a in PROFILES:
        ref = brute_front(a)
        front = fronts.build_exact_front(a)
        assert front.kind == "exact"
        assert front.complete
        got = {p.D: p.size for p in front.points}
        assert got == ref
        assert all(p.certified for p in front.points)
        assert all(p.witness is not None for p in front.points
                   if p.source in {"equality_lattice", "lp_certified",
                                   "fallback"})
        # pareto = strict prefix minima
        par = front.pareto()
        best, expect = math.inf, []
        for d in sorted(ref):
            if ref[d] < best:
                expect.append((d, ref[d]))
                best = ref[d]
        assert [(p.D, p.size) for p in par] == expect


def test_build_budget_front_matches_brute_force():
    for a in PROFILES:
        ref = brute_front(a)
        front = fronts.build_budget_front(a)
        assert front.kind == "budget"
        assert front.complete
        # budget value at every evaluated point equals the true prefix min
        best = math.inf
        prefix = {}
        for d in sorted(ref):
            best = min(best, ref[d])
            prefix[d] = best
        for p in front.points:
            assert p.certified
            assert p.size == prefix[p.D], (a, p.D, p.size, prefix[p.D])
        # formula segment covers the whole equality lattice
        zm = fronts.classify(a)
        lattice = set(zm.equality_lattice)
        assert lattice <= {p.D for p in front.points}


def test_front_store_roundtrip(tmp_path):
    a = PROFILES[0]
    store = fronts.FrontStore(tmp_path)
    assert store.get(a, "exact") is None
    front = store.get_or_build(a, "exact")
    assert store.has(a, "exact")
    loaded = store.get(a, "exact")
    assert [(p.D, p.size, p.certified, p.source) for p in loaded.points] == \
           [(p.D, p.size, p.certified, p.source) for p in front.points]
    assert loaded.complete == front.complete
    # equivalent profile spellings hit the same record
    assert store.has([Fraction(0), 0, Fraction(1, 2), Fraction(2)], "exact")
    # second build is served from cache
    again = store.get_or_build(a, "exact")
    assert len(again.points) == len(front.points)
    index = store.list()
    assert len(index) == 1 and index[0]["kind"] == "exact"


def test_plot_front(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    front = fronts.build_exact_front(PROFILES[0])
    out = tmp_path / "front.png"
    fronts.plot_front(front, path=out)
    assert out.exists() and out.stat().st_size > 0


def test_store_integer_flag_and_filters(tmp_path):
    store = fronts.FrontStore(tmp_path)
    store.get_or_build([0, 1, 0, 2], "exact")            # integer
    store.get_or_build([0, Fraction(1, 2), 0, 2], "exact")  # real
    assert fronts.is_integer_profile([0, 1, 0, 2])
    assert not fronts.is_integer_profile([0, Fraction(1, 2)])
    assert len(store.list()) == 2
    ints = store.list(integer=True)
    assert len(ints) == 1 and ints[0]["integer"] is True
    assert len(store.list(integer=False, kind="exact")) == 1
    assert store.list(n=5) == []


def test_plot_open_band_and_sources(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    from fronts.build import Front, FrontPoint
    p = [Fraction(0), Fraction(0), Fraction(1, 2), Fraction(2)]
    front = Front(profile=tuple(p), kind="exact", points=[
        FrontPoint(D=Fraction(3), size=5, certified=True,
                   source="lp_certified"),
        FrontPoint(D=Fraction(4), size=None, certified=False,
                   source="open", status="timeout", lower=4, upper=6,
                   witness=(1, 3, 5, 15)),
    ])
    out1 = tmp_path / "simple.png"
    out2 = tmp_path / "sources.png"
    fronts.plot_front(front, path=out1)
    fronts.plot_front(front, path=out2, show_sources=True)
    assert out1.stat().st_size > 0 and out2.stat().st_size > 0


def test_front_point_carries_mode():
    """Per-point mode: the unified record knows its own replay predicate."""
    a = [0, 1, 2, 0, 1, 0, 2, 1]
    fe = fronts.build_exact_front(a)
    fb = fronts.build_budget_front(a)
    assert all(p.mode == "exact" for p in fe.points)
    assert all(p.mode == "budget" for p in fb.points)
    fe2, _ = fronts.refine_front(fe)
    assert all(p.mode == "exact" for p in fe2.points)


def test_integer_tail_witnesses_rxc():
    """R(x,c) networks: every integer tail point carries a replayed network."""
    from fronts.cellmap.model import evaluate_rows

    battery = [
        [0, 1, 2, 3, 3, 2, 1, 0],
        [0, 0, 0, 0, 0, 0, 3, 3],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3],
        [0, 1, 2, 3, 4, 4, 4, 3, 2, 1, 0, 0],
    ]
    for a in battery:
        f = fronts.build_exact_front(a, with_witnesses=True)
        tails = [p for p in f.points if p.source == "integer_tail_Rxc"]
        assert tails, f"no R(x,c) points for {a}"
        for p in tails:
            assert p.witness is not None
            cost, outs, _ = evaluate_rows(list(p.witness), a)
            assert cost == p.size
            assert max(outs) == p.D          # exact-delay witness
        # без флага свидетелей нет, значения те же
        f0 = fronts.build_exact_front(a)
        assert {(p.D, p.size) for p in f0.points} \
            == {(p.D, p.size) for p in f.points}


def test_real_tail_witnesses_canonical():
    """Rational tail: canonical networks of recovered maximizers.

    Fully proven (theorem 1 + caterpillar normal form + trunk lemma), so
    these points are certified with replayed networks, not estimates."""
    from fractions import Fraction as Fr
    from fronts.cellmap.model import evaluate_rows

    battery = [
        [0, Fr(1, 2), 1, Fr(3, 2), 2, Fr(5, 2), 2, 1],
        [0, 0, Fr(1, 2), 2, 1, 0, 3, Fr(3, 2)],
        [0, 0, 0, 0, 0, 0, Fr(1, 2), Fr(1, 2)],
    ]
    for a in battery:
        f = fronts.build_exact_front(a, with_witnesses=True)
        tails = [p for p in f.points if p.source == "real_tail_canonical"]
        assert tails, f"no real-tail points for {a}"
        for p in tails:
            assert p.witness is not None and p.certified
            cost, outs, _ = evaluate_rows(list(p.witness), a)
            assert cost == p.size
            assert max(outs) == p.D


def test_deficiency_band_intermediate_filtered():
    # полоса дефекта с постоянством s_<=: s(4) == s(13/3) == 7,
    # точка 13/3 -- промежуточная (равенство размера с предыдущей
    # достижимой задержкой) и фильтруется из бюджетного фронта
    # по равенству, без LP
    a = [Fraction(1, 2), 0, 0, 1, Fraction(1, 3), 0]
    f = fronts.build_budget_front(a, allow_oracle=False)
    ds = [p.D for p in f.points]
    assert Fraction(13, 3) not in ds
    assert Fraction(4) in ds
    sizes = [p.size for p in f.points]
    assert sizes == sorted(sizes, reverse=True)      # шаги строго убывают
    assert all(s is not None for s in sizes)
    # значения при этом верные: LP-оракул подтверждает s(4)=s(13/3)=7
    from fronts.charge_lp.exact_front import certified_budget_point
    rec = certified_budget_point(a, Fraction(13, 3), timeout_s=30.0)
    assert rec.get("cost") == 7
