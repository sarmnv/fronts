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
    """Integer DP solver for P1(N, D) and P2(N, D, Q).

    The m>0 AP1 branch (nontrivial constructor profile p) is verified
    directly, not only via the P2 pipeline: experiments/eval/
    ap1_witness.py checks AP1(14,4,[8,6,4]) and AP1(8,3,[6,4,3]) with
    an independent replay (min-depth fanin closure over the emitted
    cells + the fully-connected constructor G + inputs at depths
    p_1..p_m); both satisfy depth(x_{m+1,m+n}) <= d and
    depth(x_{1,i}) <= p0 exactly, and the reconstructed size matches
    the DP state cost.  NOTE the replay must index input depths as
    p_i (x_i, i = 1..m) -- p_0 is the output deadline, NOT an input
    depth; an off-by-one there fabricates a spurious p0+2 violation.

    Depth convention for the free constructor nodes (used by the DP
    pricing and the replay):

        depth(x_{j,m}) = p_j + 1   for j < m,
        depth(x_{m,m}) = p_m       (x_{m,m} = x_m is a raw input).

    The j = m case is NOT p_m + 1; the optimal branches of both
    checked instances use j = m, so the case distinction matters.

    reconstruct for a top-level m>0 state starts from the bit spans
    (i, i), i = 1..m (the m constructor inputs); the P2 pipeline never
    exercises that entry itself (it always starts at p=(D,), m=0).
    """

    def __init__(self, q=None, max_calls: int | None = None) -> None:
        self._q = _as_int_arrivals(q) if q is not None else None
        self._uniform = q is None or all(v == 0 for v in self._q)
        self._cache: dict = {}
        self._calls = 0
        self._hits = 0
        self.max_calls = max_calls
        # branch-and-bound cap for the CURRENT top-level query (set via
        # solve_with_cap): states that cannot beat the cap are pruned.
        # Constant within one query, so cache keys stay consistent.
        self._cap: int | None = None

    @property
    def calls(self) -> int:
        return self._calls

    def _key(self, n, d, p, offset):
        if self._uniform:
            return (n, d, p)
        return (n, d, p, offset)

    def solve_with_cap(self, n, d, p=None, offset=0, cap: int | None = None):
        """solve() as branch-and-bound: totals ABOVE cap are pruned.
        Returns the true optimum when it is <= cap, otherwise a value
        > cap (a certified lower bound).  Sound because all step costs
        are non-negative: any partial total > cap can never lead to a
        root total <= cap.  Ties at exactly cap are kept so a query
        seeded with a feasible incumbent of cost cap still certifies
        the point when the optimum equals it.
        """
        old = self._cap
        self._cap = cap
        try:
            return self.solve(n, d, p, offset)
        finally:
            self._cap = old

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
        cap = self._cap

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
                        if lc >= INF or (cap is not None and lc > cap):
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
                        if lc >= INF or (cap is not None and lc > cap):
                            continue
                        rc = self.solve(n - left_width, d - 1, right_p,
                                        offset + left_width)
                        if rc >= INF:
                            continue
                        total = step_cost + lc + rc
                        if cap is not None and total > cap:
                            continue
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
                if left_cost >= INF or (cap is not None
                                        and left_cost > cap):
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
        """Set of prefix cells as original 1-indexed (a, b) spans.

        Only the ADDED cells are emitted (AP1 counts nodes to add; the
        host prefix G over inputs 1..m is given).  The top-level spans
        are the m constructor prefixes (a, m), a = 1..m.
        """
        if p is None:
            p = (d,)
        m = len(p) - 1
        cells: set[tuple[int, int]] = set()
        spans0 = [(i, i) for i in range(1, m + 1)]
        self._reconstruct_global(n, d, p, 1, spans0, cells, offset)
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
                      max_calls: int | None = None,
                      upper: int | None = None):
    """Replay-verified integer-Lin witness for a budget/exact query, or None.

    Integer arrival profiles only (ValueError on fractions).  Returns
    (cost, rows) whose replayed delay satisfies the query (<= D budget,
    == D exact), or None when the DP finds nothing, exceeds its state
    budget, or the candidate does not replay to the requested delay.
    upper: branch-and-bound bound -- totals above upper are pruned; a
    witness is returned when the optimum is <= upper (ties kept), so an
    incumbent of equal cost still certifies the point.  None disables
    pruning (unconstrained optimum).
    """
    from ..cellmap.model import F, evaluate_rows

    a_frac = tuple(F(x) for x in a)
    D = F(D)
    if D.denominator != 1:
        raise ValueError("integer Lin-DP needs an integer budget D")
    q = _as_int_arrivals(a_frac)
    # shift normalization: o_x(M, q - c) = o_x(M, q) - c for every
    # network (cell levels commute with the input shift by induction),
    # so (q, D) and (q - c, D - c), c = min(q), have exactly the same
    # feasible networks and sizes.  c shrinks the DP depth by min(q);
    # c > D means even the cheapest input violates the budget (INF).
    c = min(q)
    q = tuple(v - c for v in q)
    D_int = int(D) - c
    if D_int < 0:
        return None
    n = len(q)
    solver = LinSolver(q, max_calls=max_calls)
    try:
        best = solver.solve_with_cap(n, D_int, (D_int,), offset=0,
                                     cap=upper)
        if best >= INF or (upper is not None and best > upper):
            return None
        cells = solver.reconstruct(n, D_int, (D_int,), offset=0)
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
