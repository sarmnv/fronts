"""Integer Lin-DP (Lin et al., DAC 2024): size-optimal depth-constrained
prefix circuits -- the ORIGINAL integer algorithm.

Ported from prefixgen_refactored/src/prefixgen/gen/analytical/lin_dp.py
(numpy/prefixgen dependencies removed, state-call budget added).  Solves
Problem P1(N, D) / P2(N, D, Q) over the integer level grid via the AP1
auxiliary recurrence (paper Sections 3.2-3.5).  Integer arrival profiles
only: fractional arrivals are rejected, use the real-rational
generalization in ``real_lin`` for those (that generalization is OURS,
not from the paper; its Theorem-1 pruning is unproved over the reals).

Every returned network is a CANDIDATE: callers must replay it before use.

Reference:
    S. Lin, B. Jiang, W. Sheng, and E. Young,
    "Size-Optimized Depth-Constrained Large Parallel Prefix Circuits",
    Proc. ACM/IEEE DAC, 2024.
"""
from __future__ import annotations

import math
from functools import lru_cache

INF = 10 ** 18


class LinStateBudgetExceeded(Exception):
    """Raised when the solver exceeds its state-call budget.

    The AP2 state space grows exponentially with the slack D - d_min;
    the cap turns a runaway query into a clean None instead of a hang.
    """


def depth_xjm(p: tuple[int, ...], j: int) -> int:
    """Depth of x_{j,m} in the fully-connected part of AP1."""
    m = len(p) - 1
    if j == m:
        return p[j]
    return p[j] + 1


def valid_j(p: tuple[int, ...], j: int) -> bool:
    """Whether choice j keeps the right subproblem strictly decreasing."""
    m = len(p) - 1
    if j == m:
        return True
    return p[j - 1] > p[j] + 1


@lru_cache(maxsize=None)
def enumerate_j(p: tuple[int, ...]) -> tuple[int, ...]:
    """Admissible j values (paper Theorem 1 + strict-decrease condition)."""
    m = len(p) - 1
    if m == 0:
        return ()
    valid: list[int] = [m]
    for j in range(1, m):
        if valid_j(p, j):
            valid.append(j)
    return tuple(valid)


def _as_int_arrivals(q) -> tuple[int, ...]:
    """Validate an integer arrival vector; fractions are rejected."""
    out = []
    for x in q:
        if isinstance(x, float) and not x.is_integer():
            raise ValueError("fractional arrivals: use real_lin instead")
        if hasattr(x, "denominator") and x.denominator != 1:
            raise ValueError("fractional arrivals: use real_lin instead")
        v = int(x)
        if v < 0:
            raise ValueError("arrival times must be non-negative")
        out.append(v)
    return tuple(out)


class LinSolver:
    """Integer DP solver for P1(N, D) and P2(N, D, Q)."""

    def __init__(self, q=None, max_calls: int | None = None) -> None:
        self._q = _as_int_arrivals(q) if q is not None else None
        self._uniform = q is None or all(v == 0 for v in self._q)
        self._cache: dict = {}
        self._calls = 0
        self._hits = 0
        self.max_calls = max_calls

    @property
    def calls(self) -> int:
        return self._calls

    def _key(self, n, d, p, offset):
        if self._uniform:
            return (n, d, p)
        return (n, d, p, offset)

    def solve(self, n, d, p=None, offset=0) -> int:
        """Minimum size of AP1(n, d, p); P2 via constructor arrivals.

        For P1(N, D) call solve(N, D, (D,), 0).
        """
        if p is None:
            p = (d,)
        assert p[0] >= d
        assert all(p[i] > p[i + 1] for i in range(len(p) - 1))

        key = self._key(n, d, p, offset)
        if key in self._cache:
            self._hits += 1
            return self._cache[key][0]
        self._calls += 1
        if self.max_calls is not None and self._calls > self.max_calls:
            raise LinStateBudgetExceeded(
                f"Lin-DP exceeded {self.max_calls} state calls")

        best = INF
        choice = None
        m = len(p) - 1

        if not self._uniform and self._q is not None and n > 1:
            segment = self._q[offset:offset + n]
            min_paper_depth = max(max(segment) + 1,
                                  math.ceil(math.log2(n)))
            if d < min_paper_depth:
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
                best = 0 if self._q is not None and self._q[offset] <= d \
                    else INF
        elif d == 0:
            best = INF
        else:
            if self._uniform and d >= n - 1 and m == 0:
                best = n - 1
            lower_bound = n - 1 if self._uniform else 0

            if self._uniform:
                if m == 0:
                    right_p = (p[0], d - 1)
                    for left_width in range(1, n):
                        lc = self.solve(left_width, d - 1, p, offset)
                        if lc >= INF:
                            continue
                        rc = self.solve(n - left_width, d - 1, right_p,
                                        offset + left_width)
                        if rc >= INF:
                            continue
                        total = 1 + lc + rc
                        if total < best:
                            best = total
                            choice = (left_width, 0)
                            if best <= lower_bound:
                                break
                    self._cache[key] = (best, choice)
                    return best
                for j in enumerate_j(p):
                    step_cost = j + 1
                    dx = depth_xjm(p, j)
                    right_p = p[:j] + (dx, d - 1)
                    best_for_j = INF
                    best_lw = 0
                    for left_width in range(1, n):
                        lc = self.solve(left_width, d - 1, p, offset)
                        if lc >= INF:
                            continue
                        rc = self.solve(n - left_width, d - 1, right_p,
                                        offset + left_width)
                        if rc >= INF:
                            continue
                        total = step_cost + lc + rc
                        if total < best_for_j:
                            best_for_j = total
                            best_lw = left_width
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
                for j in enumerate_j(p):
                    step_cost = j + 1
                    dx = depth_xjm(p, j)
                    right_p = p[:j] + (dx, d - 1)
                    right_width = m + n - i
                    right_offset = offset + (i - m)
                    right_cost = self.solve(right_width, d - 1, right_p,
                                            right_offset)
                    if right_cost >= INF:
                        continue
                    total = step_cost + left_cost + right_cost
                    if total < best:
                        best = total
                        choice = (i, j)

        self._cache[key] = (best, choice)
        return best

    def get_choice(self, n, d, p, offset=0):
        key = self._key(n, d, p, offset)
        if key not in self._cache:
            self.solve(n, d, p, offset)
        return self._cache[key][1]

    def reconstruct(self, n, d, p=None, offset=0) -> set[tuple[int, int]]:
        """Set of prefix cells as original 1-indexed (a, b) spans."""
        if p is None:
            p = (d,)
        cells: set[tuple[int, int]] = set()
        self._reconstruct_global(n, d, p, 1, [], cells, offset)
        return cells

    def _reconstruct_global(self, n, d, p, start, spans, cells, offset=0):
        m = len(p) - 1
        if n <= 1 or d < 0:
            return
        choice = self.get_choice(n, d, p, offset)
        if choice is None:
            return
        i, j = choice
        tc_start = spans[-1][1] + 1 if spans else start
        cells.add((tc_start, tc_start + n - 1))
        if m == 0:
            self._reconstruct_global(i, d - 1, p, start, [], cells, offset)
            right_spans = [(start, start + i - 1)]
            self._reconstruct_global(n - i, d - 1, (p[0], d - 1), start,
                                     right_spans, cells, offset + i)
            return
        xi_end = tc_start + (i - m) - 1
        for a in range(1, j + 1):
            cells.add((spans[a - 1][0], xi_end))
        self._reconstruct_global(i - m, d - 1, p, start, spans, cells,
                                 offset)
        new_spans = spans[: j - 1] if j > 1 else []
        if j == m:
            new_spans.append(spans[m - 1])
        else:
            new_spans.append((spans[j - 1][0], spans[-1][1]))
        new_spans.append((tc_start, xi_end))
        dx = depth_xjm(p, j)
        right_p = p[:j] + (dx, d - 1)
        self._reconstruct_global(m + n - i, d - 1, right_p, start,
                                 new_spans, cells, offset + (i - m))


def lin_int_candidate(a, D, exact: bool = False,
                      max_calls: int | None = None):
    """Replay-verified integer-Lin witness for a budget/exact query, or None.

    Integer arrival profiles only (ValueError on fractions).  Returns
    (cost, rows) whose replayed delay satisfies the query (<= D budget,
    == D exact), or None when the DP finds nothing, exceeds its state
    budget, or the candidate does not replay to the requested delay.
    """
    from ..cellmap.model import F, evaluate_rows

    a_frac = tuple(F(x) for x in a)
    D = F(D)
    if D.denominator != 1:
        raise ValueError("integer Lin-DP needs an integer budget D")
    q = _as_int_arrivals(a_frac)
    n = len(q)
    solver = LinSolver(q, max_calls=max_calls)
    try:
        best = solver.solve(n, int(D), (int(D),), offset=0)
        if best >= INF:
            return None
        cells = solver.reconstruct(n, int(D), (int(D),), offset=0)
    except LinStateBudgetExceeded:
        return None
    except (ValueError, KeyError, IndexError):
        return None
    rows = [0] * n
    for x, y in cells:
        if 1 <= x <= y <= n:
            rows[y - 1] |= 1 << (x - 1)
    # reconstruction emits only the DP choice cells; mandatory cells
    # (column 0, diagonal) and companion closures are added here, exactly
    # like prefixgen's legalize_completion did
    from ..cellmap.model import legalize

    for x in range(n):
        rows[x] |= 1 | (1 << x)
    rows = legalize(rows)
    try:
        cost, outputs, _ = evaluate_rows(rows, a_frac)
    except ValueError:
        return None
    delay = max(outputs)
    if delay > D or (exact and delay != D):
        return None
    return cost, tuple(rows)
