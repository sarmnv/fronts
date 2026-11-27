"""Certified front computation (paper Sec. IV).

For every achievable delay D (from the spectrum): compute the exact-delay
LP lower bound with rational replay, try to close the point with an
independently verified upper witness (U == ceil(L)); otherwise run the
finite complete CellMap fallback. Budget front = prefix minima of the
exact front. No LP-rounding identity or constructor completeness is assumed.
"""
from __future__ import annotations

import math
from fractions import Fraction

from fronts.cellmap.model import F, ceil_fraction, evaluate_rows
from .rational_replay import (
    budget_lower_bound, exact_lower_bound, exact_lower_bound_pairs)


def certified_point(arrivals, D, upper=None, use_fallback=True,
                    max_denominator=10 ** 6, budget_first=True,
                    use_pairs=False, support_cells=None, timeout_s=None,
                    pool=None, budget_target=None):
    """Exact s_= (D) with status. upper=(cost, rows) is any sound witness.

    budget_target: optional size U of a BUDGET-feasible witness at D
    (outputs <= D; e.g. an exact witness from a smaller delay carried
    across the front).  Sound as a CG early-exit target for the budget
    stage alone -- it is never validated as an exact-D witness and never
    closes the point by itself.  When upper is also given, the smaller
    of the two costs is used as the target.

    budget_first: before the critical-output LPs, certify ONE budget LP.
    Valid because ceil(B_<= (D)) <= s_<= (D) <= s_= (D).  If its ceil
    already matches the incumbent, the point is closed without any
    critical-output LP; otherwise the exact lower bound is computed as
    before and the budget stage counts toward the per-point tallies.

    use_pairs: exact stage via the critical-PAIR formulation
    (exact_lower_bound_pairs, plan Stage 2) -- stronger per-pair bounds,
    min over pairs as the global bound.  Default False keeps the weaker
    critical-output formulation for comparison/regression.

    timeout_s: SOFT per-point wall-clock limit covering the exact-LP
    stage and the fallback (one LP solve is atomic and may overshoot).
    The exact stage is checked between per-critical LPs; if it cannot
    finish in time its partial min is DISCARDED (unsound as a global
    bound) and the certified bracket falls back to the budget bound
    ceil(B_<= (D)) <= s_= (D).  The fallback gets whatever time remains.

    pool: optional shared TreePool of tree constraints from earlier
    queries on the same profile; warm-starts the column generation of
    every LP stage (constraints are replay-validated facts, so reuse is
    sound; pass None to keep standalone behavior).
    """
    import time as _time

    from .pool import TreePool

    a = tuple(F(x) for x in arrivals)
    D = Fraction(D)
    deadline = None if timeout_s is None else _time.monotonic() + timeout_s
    if pool is None:
        # one pool per query, shared by the budget stage and every
        # per-critical LP of the exact stage: warm starts WITHIN the
        # query are a clear win (~1.6x measured); carrying pools ACROSS
        # queries/delays only bloats the LP (measured slowdown)
        pool = TreePool()

    def _remaining():
        return None if deadline is None else deadline - _time.monotonic()

    n_lp = 0
    n_replay = 0
    budget_lower = None
    if budget_first:
        target = upper[0] if upper is not None else None
        if budget_target is not None:
            target = budget_target if target is None else min(target,
                                                              budget_target)
        budget_lower = budget_lower_bound(
            a, D, rational=True, max_denominator=max_denominator,
            target=target, pool=pool)
        n_lp += budget_lower.get("n_lp", 0)
        n_replay += budget_lower.get("n_replay", 0)
        if math.isinf(budget_lower["value"]):
            return {"cost": math.inf, "rows": None, "status": "infeasible",
                    "lower": budget_lower, "n_lp": n_lp, "n_replay": n_replay}
        if upper is not None:
            cost, outputs, _ = evaluate_rows(list(upper[1]), a)
            if cost != upper[0] or max(outputs) != D:
                raise ValueError("invalid upper witness")
            if upper[0] == ceil_fraction(budget_lower["value"]):
                return {"cost": cost, "rows": tuple(upper[1]),
                        "status": "certified_without_critical",
                        "lower": budget_lower, "n_lp": n_lp,
                        "n_replay": n_replay}
        if _remaining() is not None and _remaining() <= 0:
            # budget LP alone ate the whole point budget: no exact stage,
            # no fallback; keep the certified budget bracket plus the
            # incumbent witness as the upper bound
            return {"cost": None if upper is None else upper[0],
                    "rows": None if upper is None else upper[1],
                    "status": "lp_timeout", "complete": False,
                    "lower": budget_lower, "budget_lower": budget_lower,
                    "n_lp": n_lp, "n_replay": n_replay}
    if use_pairs:
        lower = exact_lower_bound_pairs(
            a, D, rational=True, max_denominator=max_denominator,
            target=upper[0] if upper is not None else None,
            deadline=deadline)  # pairs mode: pool intentionally not wired
    else:
        lower = exact_lower_bound(
            a, D, rational=True, max_denominator=max_denominator,
            target=upper[0] if upper is not None else None,
            deadline=deadline, pool=pool)
    n_lp += lower.get("n_lp", 0)
    n_replay += lower.get("n_replay", 0)
    if lower.get("timed_out"):
        # partial exact stage: no valid exact bound; keep the certified
        # budget bracket and give the fallback the remaining time
        if _remaining() is not None and _remaining() <= 0:
            return {"cost": None if upper is None else upper[0],
                    "rows": None if upper is None else upper[1],
                    "status": "lp_timeout", "complete": False,
                    "lower": budget_lower, "budget_lower": budget_lower,
                    "n_lp": n_lp, "n_replay": n_replay}
        from fronts.fallback.search import cellmap_optimize

        ans = cellmap_optimize(a, D, exact=True, upper=upper,
                               support_cells=support_cells,
                               timeout_s=_remaining())
        if not ans.get("complete", True):
            ans["status"] = "timeout"
        elif ans["rows"] is None:
            ans["status"] = "infeasible"
        else:
            ans["status"] = "exact_fallback"
        ans["lower"] = budget_lower
        ans["budget_lower"] = budget_lower
        ans["n_lp"] = n_lp
        ans["n_replay"] = n_replay
        return ans
    if math.isinf(lower["value"]):
        return {"cost": math.inf, "rows": None, "status": "infeasible",
                "lower": lower, "budget_lower": budget_lower,
                "n_lp": n_lp, "n_replay": n_replay}
    lower_int = ceil_fraction(lower["value"])
    if upper is not None:
        cost, outputs, _ = evaluate_rows(list(upper[1]), a)
        if cost != upper[0] or max(outputs) != D:
            raise ValueError("invalid upper witness")
        if upper[0] == lower_int:
            return {"cost": cost, "rows": tuple(upper[1]),
                    "status": "certified_without_search", "lower": lower,
                    "budget_lower": budget_lower, "n_lp": n_lp,
                    "n_replay": n_replay}
    if not use_fallback:
        return {"cost": None, "rows": None, "status": "open",
                "lower": lower, "lower_int": lower_int,
                "budget_lower": budget_lower, "n_lp": n_lp,
                "n_replay": n_replay}
    from fronts.fallback.search import cellmap_optimize

    ans = cellmap_optimize(a, D, exact=True, upper=upper,
                           support_cells=support_cells,
                           timeout_s=_remaining())
    if not ans.get("complete", True):
        # timeout: cost/rows carry the incumbent (upper bound) if one was
        # found; lower bound above still holds.  NOT infeasibility.
        ans["status"] = "timeout"
    elif ans["rows"] is None:
        ans["status"] = "infeasible"  # full exhaustion: no exact-delay network
    else:
        ans["status"] = "exact_fallback"
    ans["lower"] = lower
    ans["budget_lower"] = budget_lower
    ans["n_lp"] = n_lp
    ans["n_replay"] = n_replay
    return ans


def certified_budget_point(arrivals, D, upper=None, use_fallback=True,
                           max_denominator=10 ** 6, support_cells=None,
                           timeout_s=None, pool=None):
    """s_<= (D) directly (avoids the critical-output LPs).

    timeout_s is a soft per-point wall-clock limit; the budget LP itself
    is atomic, the fallback gets the remaining time.  pool: optional
    shared TreePool, see certified_point."""
    import time as _time

    from .pool import TreePool

    a = tuple(F(x) for x in arrivals)
    D = Fraction(D)
    deadline = None if timeout_s is None else _time.monotonic() + timeout_s
    if pool is None:
        pool = TreePool()
    lower = budget_lower_bound(a, D, rational=True,
                               max_denominator=max_denominator, pool=pool)
    if math.isinf(lower["value"]):
        return {"cost": math.inf, "rows": None, "status": "infeasible",
                "lower": lower}
    lower_int = ceil_fraction(lower["value"])
    if upper is not None:
        cost, outputs, _ = evaluate_rows(list(upper[1]), a)
        if cost != upper[0] or max(outputs) > D:
            raise ValueError("invalid upper witness")
        if upper[0] == lower_int:
            return {"cost": cost, "rows": tuple(upper[1]),
                    "status": "certified_without_search", "lower": lower}
    if not use_fallback:
        return {"cost": None, "rows": None, "status": "open",
                "lower": lower, "lower_int": lower_int}
    from fronts.fallback.search import cellmap_optimize

    remaining = None if deadline is None else deadline - _time.monotonic()
    ans = cellmap_optimize(a, D, exact=False, upper=upper,
                           support_cells=support_cells,
                           timeout_s=remaining)
    if not ans.get("complete", True):
        ans["status"] = "timeout"
    elif ans["rows"] is None:
        ans["status"] = "infeasible"
    else:
        ans["status"] = "budget_fallback"
    ans["lower"] = lower
    return ans


def exact_front(arrivals, witnesses=None, use_fallback=True):
    """Full certified exact front plus budget front.

    witnesses: optional dict delay -> (cost, rows) of sound upper witnesses
    (e.g. from constructors). Returns list of per-delay records with status.
    """
    a = tuple(F(x) for x in arrivals)
    from fronts.classify import _spectrum_sets
    spec, _, _ = _spectrum_sets(a)
    points = []
    for D in spec.crit_spectrum:
        upper = witnesses.get(D) if witnesses else None
        rec = certified_point(a, D, upper=upper, use_fallback=use_fallback)
        rec["D"] = str(D)
        points.append(rec)
    best = math.inf
    for rec in reversed(points):
        c = rec["cost"]
        if c is not None and c < best:
            best = c
        rec["budget"] = best
    return {"spectrum": [str(D) for D in spec.spectrum],
            "d_min": str(spec.d_min), "points": points}
