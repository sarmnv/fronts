"""Output-sensitive certified budget Pareto front.

Implements the paper's "Direct output-sensitive Pareto recovery": recursive
bisection over the sorted candidate set with a certified budget oracle
s_<= (D).  For b finite breakpoints the number of oracle calls is
O(min{M, (b+1) log M}) where M is the number of candidates.

Semantics of the budget oracle follow certified_budget_point: a point is
*certified* when the replayed incumbent matches ceil of the rational LP
lower bound (status certified_without_search / budget_fallback), or
*infeasible* (value inf).  A *timeout* leaves the point unresolved; an
interval with an unresolved endpoint is never silently dropped: the point
is retried with a larger budget, and if still unresolved the interval is
recorded as a gap in the output.
"""
from __future__ import annotations

import json
import signal
import time
from fractions import Fraction

from fronts.cellmap.model import F, evaluate_rows

from .exact_front import certified_budget_point


class _Alarm(Exception):
    pass


def _handler(signum, frame):
    raise _Alarm()


def _rows_to_hex(rows):
    return [format(r, "x") for r in rows]


def _hex_to_rows(hexes):
    return [int(h, 16) for h in hexes]


def budget_pareto_front(arrivals, timeout_s=900, retry_timeout_s=1800,
                        ckpt_path=None, candidates=None, use_fallback=True,
                        upper_fn=None, extra=None):
    """Certified budget Pareto front over the candidate delays.

    upper_fn: optional callable D -> (cost, rows) sound budget witness
        (e.g. a real-Lin candidate constructor).  Returned witnesses are
        always replay-verified before use; a failure disables nothing.
    Returns a dict with breakpoints, evaluated points, gaps and tallies.
    """
    a = tuple(F(x) for x in arrivals)
    n = len(a)
    if candidates is None:
        from fronts.classify import integer_delays, _spectrum_sets
        fast = integer_delays(a)
        if fast is not None:
            candidates = fast
        else:
            spec, _, _ = _spectrum_sets(a)
            candidates = spec.crit_spectrum
    candidates = sorted(F(c) for c in candidates)
    M = len(candidates)
    extra = dict(extra or {})

    signal.signal(signal.SIGALRM, _handler)

    memo = {}          # idx -> rec
    incumbent = None   # (cost, rows) best budget-feasible network so far
    n_calls = 0
    gaps = []

    if ckpt_path:
        try:
            with open(ckpt_path) as f:
                for line in f:
                    r = json.loads(line)
                    idx = r.pop("_idx")
                    if r.get("rows") is not None:
                        r["rows"] = tuple(_hex_to_rows(r["rows"]))
                    memo[idx] = r  # later lines overwrite earlier ones
            # timed-out points are not done: drop them so they are retried
            for idx in [i for i, r in memo.items()
                        if r["status"] == "timeout"]:
                del memo[idx]
            for idx in sorted(memo):
                r = memo[idx]
                if r.get("rows") is not None and r.get("s") is not None:
                    cand = (r["s"], tuple(r["rows"]))
                    if incumbent is None or cand[0] < incumbent[0]:
                        incumbent = cand
        except FileNotFoundError:
            pass
    ck = open(ckpt_path, "a") if ckpt_path else None

    def upper_for(D):
        if incumbent is None:
            return None
        cost, rows = incumbent
        try:
            c, outs, _ = evaluate_rows(list(rows), a)
        except ValueError:
            return None
        if c != cost or max(outs) > D:
            return None
        return (cost, rows)

    def eval_idx(i, budget_s):
        nonlocal n_calls, incumbent
        if i in memo:
            return memo[i]
        D = candidates[i]
        upper = upper_for(D)
        if upper is None and upper_fn is not None:
            try:
                upper = upper_fn(D)
            except Exception:
                upper = None
        n_calls += 1
        t0 = time.time()
        signal.alarm(budget_s)
        try:
            rec = certified_budget_point(
                a, D, upper=upper, use_fallback=use_fallback)
            status = rec["status"]
            cost = rec.get("cost")
            rows = rec.get("rows")
        except _Alarm:
            status, cost, rows = "timeout", None, None
        finally:
            signal.alarm(0)
        sec = round(time.time() - t0, 1)
        rec_out = {"D": str(D), "status": status,
                   "s": cost if cost is None or cost != float("inf") else None,
                   "infeasible": status == "infeasible",
                   "rows": tuple(rows) if rows is not None else None,
                   "sec": sec}
        memo[i] = rec_out
        if rows is not None and cost is not None and cost != float("inf"):
            if incumbent is None or cost < incumbent[0]:
                incumbent = (cost, tuple(rows))
        if ck is not None:
            rec_ck = dict(rec_out)
            rec_ck["_idx"] = i
            if rec_ck["rows"] is not None:
                rec_ck["rows"] = _rows_to_hex(rec_ck["rows"])
            ck.write(json.dumps(rec_ck) + "\n")
            ck.flush()
        return rec_out

    def value(i):
        r = memo.get(i)
        if r is None or (r["status"] == "timeout"):
            return None
        return r["s"]

    def solve_interval(l, r, depth=0):
        # resolve endpoints, with one retry at the larger budget
        for i in (l, r):
            if i not in memo or memo[i]["status"] == "timeout":
                eval_idx(i, retry_timeout_s if i in memo else timeout_s)
        vl, vr = value(l), value(r)
        if vl is None or vr is None:
            gaps.append({"left": str(candidates[l]), "right": str(candidates[r])})
            return
        if vl == vr:
            return  # plateau (equality of certified values)
        if r == l + 1:
            return  # breakpoint at candidates[r]
        m = (l + r) // 2
        solve_interval(l, m, depth + 1)
        solve_interval(m, r, depth + 1)

    t_start = time.time()
    solve_interval(0, M - 1)

    # breakpoints: certified descents between adjacent candidates
    points = []
    for i in sorted(memo):
        r = memo[i]
        points.append({"D": str(candidates[i]), "status": r["status"],
                       "s": r["s"], "infeasible": r["infeasible"],
                       "sec": r["sec"]})
    breakpoints = []
    prev = None
    for p in points:
        if p["status"] == "timeout":
            prev = None
            continue
        s = p["s"]
        if s is None and not p["infeasible"]:
            prev = None
            continue
        key = p["infeasible"] and "inf" or s
        if prev is not None and key != prev[0]:
            breakpoints.append({"D": p["D"], "s": s,
                                "infeasible": p["infeasible"]})
        prev = (key, p)
    out = {"n": n, "M": M, "n_oracle_calls": n_calls,
           "breakpoints": breakpoints, "points": points, "gaps": gaps,
           "wall_s": round(time.time() - t_start, 1), **extra}
    if ck is not None:
        ck.close()
    return out
