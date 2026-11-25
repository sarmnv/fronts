"""Real-rational AP2 candidate constructor (Lin et al. DAC 2024 adaptation).

Vendored from prefixgen_refactored/experiments/arrival_shift/real_lin_dp.py
(colleague note 2026-11-17).  The integer AP2 recurrence uses only
comparisons, max, +1 and d-1, so it generalizes to rational input depths;
this module mirrors LinSolver with exact Fraction levels.  The Theorem-1
branch pruning (p_{j-1} > p_j + 1) is kept UNCHANGED, but its completeness
over real-arrival profiles is unproved: results are CANDIDATE incumbents
only and every returned network must pass independent replay before use.
"""
from __future__ import annotations

import math
from fractions import Fraction

INF = 10 ** 9


def _as_frac_arrivals(q) -> tuple[Fraction, ...]:
    return tuple(Fraction(x) for x in q)


def _depth_xjm(p: tuple[Fraction, ...], j: int) -> Fraction:
    m = len(p) - 1
    if j == m:
        return p[j]
    return p[j] + 1


def _enumerate_j(p: tuple[Fraction, ...]) -> tuple[int, ...]:
    m = len(p) - 1
    if m == 0:
        return ()
    valid: list[int] = [m]
    for j in range(1, m):
        if p[j - 1] > p[j] + 1:
            valid.append(j)
    return tuple(valid)


from .lin_dp import LinStateBudgetExceeded  # noqa: E402  (single class)


class RealLinSolver:
    """AP1/AP2 over rational levels, exact arithmetic."""

    def __init__(self, q=None, max_calls=None) -> None:
        self._q = _as_frac_arrivals(q) if q is not None else None
        self._uniform = q is None or all(v == 0 for v in self._q)
        self._cache: dict = {}
        self.calls = 0
        self.hits = 0
        self.max_calls = max_calls

    def solve(self, n, d, p=None, offset=0):
        d = Fraction(d)
        if p is None:
            p = (d,)
        p = tuple(Fraction(x) for x in p)
        assert p[0] >= d
        assert all(p[i] > p[i + 1] for i in range(len(p) - 1))

        key = (n, d, p, 0 if self._uniform else offset)
        if key in self._cache:
            self.hits += 1
            return self._cache[key][0]
        self.calls += 1
        if self.max_calls is not None and self.calls > self.max_calls:
            raise LinStateBudgetExceeded(
                f"Lin-DP exceeded {self.max_calls} state calls")

        best = INF
        choice = None
        m = len(p) - 1

        if not self._uniform and self._q is not None and n > 1:
            segment = self._q[offset:offset + n]
            if d < max(segment) + 1:          # exact guard (replaces ceil prune)
                self._cache[key] = (INF, None)
                return INF

        if n <= 0:
            best = 0
        elif d < 0:
            best = INF
        elif n == 1:
            if self._uniform:
                best = 0
            else:
                best = 0 if self._q is not None and self._q[offset] <= d else INF
        elif d == 0:
            best = INF
        else:
            if self._uniform and d >= n - 1 and m == 0:
                best = n - 1
            lower_bound = n - 1 if self._uniform else 0

            if self._uniform:
                if m == 0:
                    right_p = (p[0], d - 1)
                    for lw in range(1, n):
                        lc = self.solve(lw, d - 1, p, offset)
                        if lc >= INF:
                            continue
                        rc = self.solve(n - lw, d - 1, right_p, offset + lw)
                        if rc >= INF:
                            continue
                        total = 1 + lc + rc
                        if total < best:
                            best = total
                            choice = (lw, 0)
                            if best <= lower_bound:
                                break
                    self._cache[key] = (best, choice)
                    return best
                for j in _enumerate_j(p):
                    step_cost = j + 1
                    dx = _depth_xjm(p, j)
                    right_p = p[:j] + (dx, d - 1)
                    best_for_j = INF
                    best_lw = 0
                    for lw in range(1, n):
                        lc = self.solve(lw, d - 1, p, offset)
                        if lc >= INF:
                            continue
                        rc = self.solve(n - lw, d - 1, right_p,
                                        offset + lw)
                        if rc >= INF:
                            continue
                        total = step_cost + lc + rc
                        if total < best_for_j:
                            best_for_j = total
                            best_lw = lw
                            if best_for_j <= lower_bound:
                                break
                    if best_for_j < best:
                        best = best_for_j
                        choice = (m + best_lw, j)
                        if best <= lower_bound:
                            break
                self._cache[key] = (best, choice)
                return best

            for i in range(m + 1, m + n):
                left_width = i - m
                left_cost = self.solve(left_width, d - 1, p, offset)
                if left_cost >= INF:
                    continue
                if m == 0:
                    right_p = (p[0], d - 1)
                    right_cost = self.solve(n - i, d - 1, right_p,
                                            offset + i)
                    if right_cost >= INF:
                        continue
                    total = 1 + left_cost + right_cost
                    if total < best:
                        best = total
                        choice = (i, 0)
                    continue
                for j in _enumerate_j(p):
                    step_cost = j + 1
                    dx = _depth_xjm(p, j)
                    right_p = p[:j] + (dx, d - 1)
                    right_width = m + n - i
                    right_cost = self.solve(right_width, d - 1, right_p,
                                            offset + (i - m))
                    if right_cost >= INF:
                        continue
                    total = step_cost + left_cost + right_cost
                    if total < best:
                        best = total
                        choice = (i, j)

        self._cache[key] = (best, choice)
        return best

    def get_choice(self, n, d, p=None, offset=0):
        d = Fraction(d)
        if p is None:
            p = (d,)
        p = tuple(Fraction(x) for x in p)
        key = (n, d, p, 0 if self._uniform else offset)
        if key not in self._cache:
            self.solve(n, d, p, offset)
        return self._cache[key][1]


def solve_p2_real(n, D, q):
    """Budget s_<= (D; a) for rational arrivals.  Returns (size, cells)."""
    solver = RealLinSolver(q)
    D = Fraction(D)
    best = solver.solve(n, D + 1, None, 0)
    cells = _reconstruct(solver, n, D + 1)
    return best, cells


def _reconstruct(solver: RealLinSolver, n, d, offset=0):
    """Exact mirror of LinSolver._reconstruct_global over Fraction levels."""
    cells: set[tuple[int, int]] = set()

    def rec(n, d, p, start, spans, offset):
        m = len(p) - 1
        if n <= 1 or d < 0:
            return
        choice = solver.get_choice(n, d, p, offset)
        if choice is None:
            return
        i, j = choice
        tc_start = spans[-1][1] + 1 if spans else start
        cells.add((tc_start, tc_start + n - 1))
        if m == 0:
            rec(i, d - 1, p, start, [], offset)
            rec(n - i, d - 1, (p[0], d - 1), start,
                [(start, start + i - 1)], offset + i)
            return
        xi_end = tc_start + (i - m) - 1
        for a in range(1, j + 1):
            cells.add((spans[a - 1][0], xi_end))
        rec(i - m, d - 1, p, start, spans, offset)
        new_spans = spans[: j - 1] if j > 1 else []
        if j == m:
            new_spans.append(spans[m - 1])
        else:
            new_spans.append((spans[j - 1][0], spans[-1][1]))
        new_spans.append((tc_start, xi_end))
        dx = _depth_xjm(p, j)
        rec(m + n - i, d - 1, p[:j] + (dx, d - 1), start, new_spans,
            offset + (i - m))

    d = Fraction(d)
    rec(n, d, (d,), 1, [], offset)
    return cells


def cells_to_cellmap(n, cells):
    """Mirror of lin_to_cellmap: paper spans (1-indexed a,b) -> binary matrix."""
    M = [[0] * n for _ in range(n)]
    for v in range(n):
        M[v][0] = 1
        M[v][v] = 1
    for a, b in cells:
        if 1 <= a <= b <= n:
            M[b - 1][a - 1] = 1
    return M


def solve_p2_real(n, D, q):
    """s_<= (D; a) for rational arrivals.  D in our level convention
    (paper budget).  Returns (size, binary matrix) or (None, None)."""
    solver = RealLinSolver(q)
    D = Fraction(D)
    best = solver.solve(n, D, (D,), offset=0)
    if best >= INF:
        return None, None
    cells = _reconstruct(solver, n, D, offset=0)
    return best, cells_to_cellmap(n, cells)


def lin_candidate(a, D, exact: bool = False, max_calls: int | None = None):
    """Replay-verified real-Lin witness for a budget/exact query, or None.

    Returns (cost, rows) whose replayed delay satisfies the query
    (<= D for budget, == D for exact), or None when the constructor
    fails, exceeds its state budget (the AP2 state space grows
    exponentially with D), or its candidate does not replay to the
    requested delay.  The candidate is NEVER trusted before replay.
    """
    from ..cellmap.model import F, evaluate_rows

    a = tuple(F(x) for x in a)
    D = F(D)
    if all(x.denominator == 1 for x in a) and D.denominator == 1:
        # integer profiles: the ORIGINAL integer Lin-DP (fast int
        # arithmetic); the real-rational solver below is our extension
        from .lin_dp import lin_int_candidate

        return lin_int_candidate(a, D, exact=exact, max_calls=max_calls)
    solver = RealLinSolver(a, max_calls=max_calls)
    try:
        best = solver.solve(len(a), D, (D,), offset=0)
        if best >= INF:
            return None
        cells = _reconstruct(solver, len(a), D, offset=0)
        M = cells_to_cellmap(len(a), cells)
    except LinStateBudgetExceeded:
        return None
    except (ValueError, KeyError, IndexError):
        return None
    rows = [sum(1 << u for u in range(len(a)) if M[v][u])
            for v in range(len(a))]
    # reconstruction emits only the DP choice cells; add mandatory cells
    # and companion closures before replay (prefixgen legalize_completion)
    from ..cellmap.model import legalize

    for x in range(len(a)):
        rows[x] |= 1 | (1 << x)
    rows = legalize(rows)
    try:
        cost, outputs, _ = evaluate_rows(rows, a)
    except ValueError:
        return None
    delay = max(outputs)
    if delay > D or (exact and delay != D):
        return None
    return cost, tuple(rows)
