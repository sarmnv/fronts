"""Per-point timeouts: partial results carry a certified bracket."""
from __future__ import annotations

from fractions import Fraction

import fronts
from fronts.fallback.search import cellmap_optimize

A8 = [0, 0, Fraction(1, 2), 2, 1, 0, 3, Fraction(3, 2)]
D_INTERMEDIATE = Fraction(11, 2)   # known to require the fallback search


def test_cellmap_optimize_timeout(monkeypatch):
    # reference (Python) path: the search takes ~10-30 ms here, so a
    # micro-budget stops it mid-search deterministically
    monkeypatch.setenv("PREFIXGEN_DISABLE_NUMBA", "1")
    rec = cellmap_optimize(A8, D_INTERMEDIATE, exact=True, timeout_s=1e-4)
    assert rec["complete"] is False
    assert rec["status"] == "timeout"
    # partial result: incumbent (upper) may or may not be present
    if rec["rows"] is not None:
        assert rec["cost"] < float("inf")


def test_cellmap_optimize_timeout_numba():
    # JIT path: a micro-budget may legitimately expire AFTER the kernel
    # finished -- then the result must be the certified optimum
    rec = cellmap_optimize(A8, D_INTERMEDIATE, exact=True, timeout_s=1e-4)
    if rec["complete"]:
        ref = cellmap_optimize(A8, D_INTERMEDIATE, exact=True)
        assert rec["status"] == "ok" and rec["cost"] == ref["cost"]
    else:
        assert rec["status"] == "timeout"
        if rec["rows"] is not None:
            assert rec["cost"] < float("inf")


def test_cellmap_optimize_terminal_statuses():
    ok = cellmap_optimize([0, 0, Fraction(1, 2), 2], Fraction(4), exact=True)
    assert ok["complete"] and ok["status"] == "ok" and ok["rows"] is not None
    bad = cellmap_optimize([0, 0, Fraction(1, 2), 2], Fraction(99, 10),
                           exact=True)
    assert bad["complete"] and bad["status"] == "infeasible"
    assert bad["rows"] is None


def test_certified_point_timeout_keeps_lower_bound():
    rec = fronts.certified_point(A8, D_INTERMEDIATE, timeout_s=1e-4)
    # the tiny budget is spent before/inside the LP stage ("lp_timeout")
    # or inside the fallback ("timeout"), depending on where it runs out
    assert rec["status"] in ("timeout", "lp_timeout")
    assert rec["complete"] is False
    # a verified lower bound (exact or budget) is recorded either way
    assert rec["lower"] is not None
    assert rec["lower"]["value"] != float("inf")


def test_open_point_bracket_in_front_and_store(tmp_path):
    rec = fronts.certified_point(A8, D_INTERMEDIATE, timeout_s=1e-4)
    from fronts.build import Front, FrontPoint, _oracle_point
    pt = _oracle_point(tuple(fronts.F(x) for x in A8), D_INTERMEDIATE, rec,
                       exact=True)
    assert not pt.certified and pt.status in ("timeout", "lp_timeout")
    assert pt.lower is not None
    if pt.upper is not None:
        assert pt.lower <= pt.upper and pt.witness is not None
    front = Front(profile=tuple(fronts.F(x) for x in A8), kind="exact",
                  points=[pt])
    assert not front.complete
    store = fronts.FrontStore(tmp_path)
    store.put(front)
    loaded = store.get(A8, "exact")
    q = loaded.points[0]
    assert (q.lower, q.upper, q.status, q.certified) == \
           (pt.lower, pt.upper, pt.status, pt.certified)
    assert q.witness == pt.witness


def test_build_exact_front_with_timeout_consistent():
    front = fronts.build_exact_front(A8, timeout_s=1e-4)
    zm = fronts.classify(A8)
    # zone-lattice and tail points are certified regardless of timeouts
    lat = {p.D for p in front.points if p.source == "equality_lattice"}
    assert lat == set(zm.equality_lattice)
    tail = {p.D for p in front.points if p.source == "tail_dp"}
    assert tail == {d for d in zm.delays if d > zm.d_ripple}
    for p in front.points:
        if not p.certified:
            assert p.status in ("timeout", "lp_timeout") and p.lower is not None
    assert front.complete == all(p.certified for p in front.points)


def test_refine_closes_open_points(tmp_path):
    store = fronts.FrontStore(tmp_path)
    front = fronts.build_exact_front(A8, timeout_s=1e-4)
    assert not front.complete
    n_open = sum(1 for p in front.points if not p.certified)
    store.put(front)
    # досчёт без лимита закрывает всё
    refined, closed = store.refine(A8, "exact", timeout_s=None)
    assert closed == n_open
    assert refined.complete
    assert all(p.certified for p in refined.points)
    # запись на диске обновлена
    reloaded = store.get(A8, "exact")
    assert reloaded.complete
    # повторный refine — нечего досчитывать
    again, closed2 = store.refine(A8, "exact")
    assert closed2 == 0 and again.complete


def test_exact_lower_bound_deadline_discards_partial_min():
    import time
    from fronts.charge_lp.rational_replay import exact_lower_bound
    rec = exact_lower_bound([0, 0, Fraction(1, 2), 2], Fraction(4),
                            rational=False, deadline=time.monotonic() - 1)
    assert rec["timed_out"] is True
    # a min over a subset of critical outputs is unsound: no value at all
    assert rec["value"] == float("inf")


def test_lp_timeout_keeps_budget_bracket_and_incumbent():
    # uniform-4 at D=2 with a deliberately suboptimal (+1) incumbent:
    # the budget bound cannot close it, the point budget is already spent
    a = [Fraction(0)] * 4
    nets = _brute_networks_with_delay(a, Fraction(2))
    s_opt = nets[0][0]
    s_sub, rows_sub = [c for c in nets if c[0] == s_opt + 1][0]
    rec = fronts.certified_point(a, Fraction(2), upper=(s_sub, rows_sub),
                                 timeout_s=1e-9)
    assert rec["status"] == "lp_timeout"
    # bracket: certified budget lower bound + the incumbent as upper
    assert rec["lower"]["value"] != float("inf")
    assert rec["cost"] == s_sub and rec["rows"] == rows_sub
    from fronts.build import _oracle_point
    pt = _oracle_point(tuple(a), Fraction(2), rec, exact=True)
    assert not pt.certified and pt.upper == s_sub and pt.witness is not None


def test_cellmap_optimize_nonpositive_timeout_fires_immediately():
    import time
    t0 = time.monotonic()
    rec = cellmap_optimize(A8, D_INTERMEDIATE, exact=True, timeout_s=0)
    assert time.monotonic() - t0 < 5
    assert rec["complete"] is False and rec["status"] == "timeout"


def _brute_networks_with_delay(a, d):
    from fronts.cellmap.enumerator import all_networks
    from fronts.cellmap.model import evaluate_rows
    out = []
    for rows in all_networks(len(a)):
        cost, outputs, _ = evaluate_rows(list(rows), a)
        if max(outputs) == d:
            out.append((cost, tuple(rows)))
    return sorted(out)


def test_one_cell_protocol_exhaustion():
    # incumbent optimal: window search at K=U-1 exhausts -> incumbent certified
    a = [Fraction(0), Fraction(0), Fraction(1, 2), Fraction(2)]
    nets = _brute_networks_with_delay(a, Fraction(4))
    s_opt, rows_opt = nets[0]
    from fronts.build import Front, FrontPoint, refine_front
    pt = FrontPoint(D=Fraction(4), size=None, certified=False, source="open",
                    status="timeout", lower=s_opt - 1, upper=s_opt,
                    witness=rows_opt)
    front = Front(profile=tuple(a), kind="exact", points=[pt])
    refined, closed = refine_front(front, timeout_s=60)
    assert closed == 1
    q = refined.points[0]
    assert q.certified and q.size == s_opt
    assert q.status == "one_cell_exhaustion"


def test_one_cell_protocol_found():
    # incumbent suboptimal by one: window search finds the optimum
    a = [Fraction(0)] * 4
    nets = _brute_networks_with_delay(a, Fraction(2))
    s_opt, rows_opt = nets[0]
    sub = [c for c in nets if c[0] == s_opt + 1]
    assert sub, "need a suboptimal-by-one witness for this test"
    s_sub, rows_sub = sub[0]
    from fronts.build import FrontPoint, _close_one_cell
    pt = FrontPoint(D=Fraction(2), size=None, certified=False, source="open",
                    status="timeout", lower=s_opt, upper=s_sub,
                    witness=rows_sub)
    q = _close_one_cell(tuple(a), pt, exact=True, timeout_s=60)
    assert q is not None and q.certified and q.size == s_opt
    assert q.status == "one_cell_witness"
    # найденный свидетель действительно достигает задержки и размера
    from fronts.cellmap.model import evaluate_rows
    cost, outputs, _ = evaluate_rows(list(q.witness), a)
    assert cost == s_opt and max(outputs) == Fraction(2)
