"""EXPERIMENTAL exact-delay variant of the real Lin-DP (AP2 + tight path).

The budget AP2 recurrence tracks "all outputs <= d".  This module adds a
boolean TIGHT dimension: a state is tight when at least one leaf-to-root
path has level exactly d (zero slack).  A leaf is tight iff a_v == d; a
split is tight when one child is tight (its tight path extends through
the combining cell, +1 level) and the other child is budget-feasible:

    s_= (D)  candidate  =  E(N, D, (D,))

STATUS: UNPROVED, and NOT an exact oracle -- exhaustive validation on
small profiles (experiments/lin_exact_dp.py, stage 1) shows the DP value
overestimates s_= on ~7% of points: the exact optimum can lie outside
AP2's decomposition class (e.g. cascade last rows over a ripple prefix).
In return, every produced candidate is replay-verified (delay == D), so
the module is used purely as an UPPER-WITNESS CONSTRUCTOR for exact
queries, where it is often optimal in practice (it closed 7 of 8 open
db points, matching the LP lower bound on each).
"""
from __future__ import annotations

from fractions import Fraction

from ..cellmap.model import F, evaluate_rows, legalize
from .lin_dp import LinStateBudgetExceeded
from .real_lin import INF, RealLinSolver, _depth_xjm, _enumerate_j


class ExactLinSolver(RealLinSolver):
    """AP2 with a tight-path dimension: E(state) = min size with all
    outputs <= d AND at least one path of level exactly d."""

    def __init__(self, q=None, max_calls=None) -> None:
        super().__init__(q, max_calls)
        self._ecache: dict = {}

    def _tick(self) -> None:
        self.calls += 1
        if self.max_calls is not None and self.calls > self.max_calls:
            raise LinStateBudgetExceeded(
                f"exact Lin-DP exceeded {self.max_calls} state calls")

    def _tight_possible(self, n: int, d: Fraction, offset: int) -> bool:
        """Some leaf v of the segment can sit on a tight path: d - a_v
        must be a non-negative integer <= n-1 (candidate-lattice check)."""
        for v in range(offset, offset + n):
            a = Fraction(0) if self._uniform else self._q[v]
            k = d - a
            if k.denominator == 1 and 0 <= k <= n - 1:
                return True
        return False

    def solve_exact(self, n, d, p=None, offset=0):
        if p is None:
            p = (d,)
        p = tuple(Fraction(x) for x in p)
        key = (n, d, p, 0 if self._uniform else offset)
        if key in self._ecache:
            return self._ecache[key][0]
        self._tick()
        m = len(p) - 1
        best, choice = INF, None

        if n >= 1 and not self._tight_possible(n, d, offset):
            self._ecache[key] = (INF, None)
            return INF
        if n <= 0 or d < 0:
            best = INF
        elif n == 1:
            a0 = Fraction(0) if self._uniform else self._q[offset]
            best = 0 if a0 == d else INF
        elif d == 0:
            best = INF
        else:
            lower = self.solve(n, d, p, offset)      # E >= B prune
            if lower >= INF:
                self._ecache[key] = (INF, None)
                return INF
            if self._uniform:
                if m == 0:
                    right_p = (p[0], d - 1)
                    for lw in range(1, n):
                        c1 = (self.solve_exact(lw, d - 1, p, offset)
                              + self.solve(n - lw, d - 1, right_p,
                                           offset + lw))
                        c2 = (self.solve(lw, d - 1, p, offset)
                              + self.solve_exact(n - lw, d - 1, right_p,
                                                 offset + lw))
                        total = 1 + min(c1, c2)
                        if total < best:
                            best = total
                            choice = (lw, 0, "L" if c1 <= c2 else "R")
                            if best <= lower:
                                break
                else:
                    for j in _enumerate_j(p):
                        step = j + 1
                        dx = _depth_xjm(p, j)
                        right_p = p[:j] + (dx, d - 1)
                        bj, blw, bside = INF, 0, None
                        for lw in range(1, n):
                            c1 = (self.solve_exact(lw, d - 1, p, offset)
                                  + self.solve(n - lw, d - 1, right_p,
                                               offset + lw))
                            c2 = (self.solve(lw, d - 1, p, offset)
                                  + self.solve_exact(n - lw, d - 1, right_p,
                                                     offset + lw))
                            t = step + min(c1, c2)
                            if t < bj:
                                bj, blw = t, lw
                                bside = "L" if c1 <= c2 else "R"
                                if bj <= lower:
                                    break
                        if bj < best:
                            best, choice = bj, (m + blw, j, bside)
                            if best <= lower:
                                break
            else:
                for i in range(m + 1, m + n):
                    lB = self.solve(i - m, d - 1, p, offset)
                    lE = self.solve_exact(i - m, d - 1, p, offset)
                    if m == 0:
                        right_p = (p[0], d - 1)
                        rB = self.solve(n - i, d - 1, right_p, offset + i)
                        rE = self.solve_exact(n - i, d - 1, right_p,
                                              offset + i)
                        c1, c2 = lE + rB, lB + rE
                        t = 1 + min(c1, c2)
                        if t < best:
                            best = t
                            choice = (i, 0, "L" if c1 <= c2 else "R")
                        continue
                    for j in _enumerate_j(p):
                        step = j + 1
                        dx = _depth_xjm(p, j)
                        right_p = p[:j] + (dx, d - 1)
                        rB = self.solve(m + n - i, d - 1, right_p,
                                        offset + (i - m))
                        rE = self.solve_exact(m + n - i, d - 1, right_p,
                                              offset + (i - m))
                        c1, c2 = lE + rB, lB + rE
                        t = step + min(c1, c2)
                        if t < best:
                            best = t
                            choice = (i, j, "L" if c1 <= c2 else "R")
        self._ecache[key] = (best, choice)
        return best

    def get_echoice(self, n, d, p, offset=0):
        d = Fraction(d)
        p = tuple(Fraction(x) for x in (p if p is not None else (d,)))
        key = (n, d, p, 0 if self._uniform else offset)
        if key not in self._ecache:
            self.solve_exact(n, d, p, offset)
        return self._ecache[key][1]


def _reconstruct_exact(solver: ExactLinSolver, n, d, offset=0):
    """Cells of a tight network, mirroring real_lin._reconstruct with the
    tight flag threaded through the recorded sides."""
    cells: set[tuple[int, int]] = set()

    def rec(n, d, p, start, spans, offset, tight):
        m = len(p) - 1
        if n <= 1 or d < 0:
            return
        if tight:
            ch = solver.get_echoice(n, d, p, offset)
            if ch is None:
                return
            i, j, side = ch
        else:
            ch = solver.get_choice(n, d, p, offset)
            if ch is None:
                return
            i, j = ch
            side = None
        tc_start = spans[-1][1] + 1 if spans else start
        cells.add((tc_start, tc_start + n - 1))
        if m == 0:
            rec(i, d - 1, p, start, [], offset, tight and side == "L")
            rec(n - i, d - 1, (p[0], d - 1), start,
                [(start, start + i - 1)], offset + i, tight and side == "R")
            return
        xi_end = tc_start + (i - m) - 1
        for a in range(1, j + 1):
            cells.add((spans[a - 1][0], xi_end))
        rec(i - m, d - 1, p, start, spans, offset, tight and side == "L")
        new_spans = spans[: j - 1] if j > 1 else []
        if j == m:
            new_spans.append(spans[m - 1])
        else:
            new_spans.append((spans[j - 1][0], spans[-1][1]))
        new_spans.append((tc_start, xi_end))
        dx = _depth_xjm(p, j)
        right_p = p[:j] + (dx, d - 1)
        rec(m + n - i, d - 1, right_p, start, new_spans,
            offset + (i - m), tight and side == "R")

    d = Fraction(d)
    rec(n, d, (d,), 1, [], offset, True)
    return cells


def exact_lin_candidate(a, D, max_calls: int | None = 2_000_000):
    """Replay-verified EXACT-delay Lin candidate, or None."""
    a = tuple(F(x) for x in a)
    D = F(D)
    solver = ExactLinSolver(a, max_calls=max_calls)
    try:
        best = solver.solve_exact(len(a), D, (D,), 0)
        if best >= INF:
            return None
        cells = _reconstruct_exact(solver, len(a), D)
    except LinStateBudgetExceeded:
        return None
    n = len(a)
    rows = [0] * n
    for x, y in cells:
        if 1 <= x <= y <= n:
            rows[y - 1] |= 1 << (x - 1)
    for x in range(n):
        rows[x] |= 1 | (1 << x)
    rows = legalize(rows)
    try:
        cost, outputs, _ = evaluate_rows(rows, a)
    except ValueError:
        return None
    if max(outputs) != D:
        return None
    return cost, tuple(rows)
