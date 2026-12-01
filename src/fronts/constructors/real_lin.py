"""Real-rational AP2 constructor (Lin et al. DAC 2024 adaptation).

Vendored from prefixgen_refactored/experiments/arrival_shift/real_lin_dp.py
(colleague note 2026-11-17).  OPTIMALITY (theorist 2026-12-01): for the
root query the Fraction recursion is value-equivalent to the INTEGER
Lin-DP on the rounded profile -- H = floor(D), b_v = H + ceil(a_v - D).
Indeed o_x(M,b) = H + ceil(o_x(M,a) - D) for every network (cell levels
commute with integer shifts and with ceil), so the same networks are
feasible and s_a^<=(D) = s_b^<=(H); the reachable states of the real
recursion are integer shifts of the integer ones, all transitions and
the Theorem-1 pruning agree after the shift.  Hence the real recursion
is exactly as optimal as the integer Lin-DP; a separate real pruning
theorem is NOT needed.  Arbitrary manual `solve` calls with a foreign
initial p are not covered (front builders never use them).

The scaled-integer fast path (unit = lcm of denominators) mirrors the
Fraction recursion with one original depth unit = `unit` scaled units
(fix 2026-12-01: _depth_xjm_int adds `unit`, not 1).  Candidates are
still replay-verified by callers before use.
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
    """AP1/AP2 over rational levels, exact arithmetic.

    All levels of a profile with common denominator structure are multiples
    of 1/unit (unit = lcm of the arrival denominators).  When the query
    level d shares this grid the whole DP runs on SCALED INTEGERS
    (d' = d*unit): identical state space, native int keys/comparisons.
    This is purely an arithmetic speedup -- one cell still adds `unit`
    scaled units (one original time unit), so the problem is NOT an
    instance of the integer Lin problem and inherits no theorem.
    Queries off the grid fall back to the Fraction path.
    """

    def __init__(self, q=None, max_calls=None) -> None:
        self._q = _as_frac_arrivals(q) if q is not None else None
        self._uniform = q is None or all(v == 0 for v in self._q)
        self._cache: dict = {}
        self._cache_i: dict = {}
        self.calls = 0
        self.hits = 0
        self.max_calls = max_calls
        self._unit = 1
        self._qs = None
        self._qmax = None
        if self._q is not None:
            from math import gcd, lcm
            unit = 1
            for x in self._q:
                unit = lcm(unit, x.denominator)
            self._unit = unit
            if unit > 1:
                self._qs = tuple(int(x * unit) for x in self._q)
                # sparse table for O(1) range maxima of the scaled arrivals
                st = [list(self._qs)]
                k = 1
                while (1 << k) <= len(self._qs):
                    prev = st[-1]
                    half = 1 << (k - 1)
                    st.append([max(prev[i], prev[i + half])
                               for i in range(len(self._qs) - (1 << k) + 1)])
                    k += 1
                self._qmax = st
            else:
                self._qs = tuple(int(x) for x in self._q)

    def _range_max(self, lo: int, hi: int) -> int:
        """max(qs[lo:hi]) over the scaled integer arrivals."""
        length = hi - lo
        k = length.bit_length() - 1
        row = self._qmax[k]
        return max(row[lo], row[hi - (1 << k)])

    def solve(self, n, d, p=None, offset=0):
        if p is None:
            p = (d,)
        # normalize only what is not already a Fraction (cache hits pay
        # nothing)
        if type(d) is not Fraction:
            d = Fraction(d)
        if not all(type(x) is Fraction for x in p):
            p = tuple(Fraction(x) for x in p)
        assert p[0] >= d
        assert all(p[i] > p[i + 1] for i in range(len(p) - 1))

        if self._qs is not None and self._unit > 1:
            ds = d * self._unit
            ps = tuple(x * self._unit for x in p)
            if ds.denominator == 1 and all(x.denominator == 1 for x in ps):
                return self._solve_int(n, int(ds),
                                       tuple(int(x) for x in ps), offset)
        return self._solve_frac(n, d, p, offset)

    # -------------------------------------------------- integer grid path
    def _enumerate_j_int(self, p):
        m = len(p) - 1
        if m == 0:
            return ()
        u = self._unit
        valid = [m]
        for j in range(1, m):
            if p[j - 1] > p[j] + u:
                valid.append(j)
        return tuple(valid)

    def _depth_xjm_int(self, p, j):
        m = len(p) - 1
        if j == m:
            return p[j]
        return p[j] + self._unit  # one original depth unit = _unit scaled

    def _solve_int(self, n, d, p, offset):
        """Mirror of _solve_frac on scaled integers; level step = unit."""
        u = self._unit
        key = (n, d, p, 0 if self._uniform else offset)
        if key in self._cache_i:
            self.hits += 1
            return self._cache_i[key][0]
        self.calls += 1
        if self.max_calls is not None and self.calls > self.max_calls:
            raise LinStateBudgetExceeded(
                f"Lin-DP exceeded {self.max_calls} state calls")

        best = INF
        choice = None
        m = len(p) - 1

        if not self._uniform and self._qs is not None and n > 1:
            if d < self._range_max(offset, offset + n) + u:
                self._cache_i[key] = (INF, None)
                return INF

        if n <= 0:
            best = 0
        elif d < 0:
            best = INF
        elif n == 1:
            if self._uniform:
                best = 0
            else:
                best = 0 if self._qs is not None \
                    and self._qs[offset] <= d else INF
        elif d == 0:
            best = INF
        else:
            if self._uniform and d >= (n - 1) * u and m == 0:
                best = n - 1
            lower_bound = n - 1

            if self._uniform:
                if m == 0:
                    right_p = (p[0], d - u)
                    for lw in range(1, n):
                        lc = self._solve_int(lw, d - u, p, offset)
                        if lc >= INF:
                            continue
                        rc = self._solve_int(n - lw, d - u, right_p,
                                             offset + lw)
                        if rc >= INF:
                            continue
                        total = 1 + lc + rc
                        if total < best:
                            best = total
                            choice = (lw, 0)
                            if best <= lower_bound:
                                break
                    self._cache_i[key] = (best, choice)
                    return best
                for j in self._enumerate_j_int(p):
                    step_cost = j + 1
                    dx = self._depth_xjm_int(p, j)
                    right_p = p[:j] + (dx, d - u)
                    best_for_j = INF
                    best_lw = 0
                    for lw in range(1, n):
                        lc = self._solve_int(lw, d - u, p, offset)
                        if lc >= INF:
                            continue
                        rc = self._solve_int(n - lw, d - u, right_p,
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
                self._cache_i[key] = (best, choice)
                return best

            for i in range(m + 1, m + n):
                left_width = i - m
                left_cost = self._solve_int(left_width, d - u, p, offset)
                if left_cost >= INF:
                    continue
                if m == 0:
                    right_p = (p[0], d - u)
                    right_cost = self._solve_int(n - i, d - u, right_p,
                                                 offset + i)
                    if right_cost >= INF:
                        continue
                    total = 1 + left_cost + right_cost
                    if total < best:
                        best = total
                        choice = (i, 0)
                        if best <= lower_bound:
                            break
                    continue
                for j in self._enumerate_j_int(p):
                    step_cost = j + 1
                    dx = self._depth_xjm_int(p, j)
                    right_p = p[:j] + (dx, d - u)
                    right_width = m + n - i
                    right_cost = self._solve_int(right_width, d - u, right_p,
                                                 offset + (i - m))
                    if right_cost >= INF:
                        continue
                    total = step_cost + left_cost + right_cost
                    if total < best:
                        best = total
                        choice = (i, j)
                        if best <= lower_bound:
                            break
                if best <= lower_bound:
                    break

        self._cache_i[key] = (best, choice)
        return best

    # ------------------------------------------------------ Fraction path
    def _solve_frac(self, n, d, p, offset):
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
            lower_bound = n - 1   # valid for every prefix network on n outputs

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
                        if best <= lower_bound:
                            break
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
                        if best <= lower_bound:
                            break
                if best <= lower_bound:
                    break

        self._cache[key] = (best, choice)
        return best

    def get_choice(self, n, d, p=None, offset=0):
        if p is None:
            p = (d,)
        if type(d) is not Fraction:
            d = Fraction(d)
        if not all(type(x) is Fraction for x in p):
            p = tuple(Fraction(x) for x in p)
        if self._qs is not None and self._unit > 1:
            ds = d * self._unit
            ps = tuple(x * self._unit for x in p)
            if ds.denominator == 1 and all(x.denominator == 1 for x in ps):
                key = (n, int(ds), tuple(int(x) for x in ps),
                       0 if self._uniform else offset)
                if key not in self._cache_i:
                    self._solve_int(n, key[1], key[2], offset)
                return self._cache_i[key][1]
        key = (n, d, p, 0 if self._uniform else offset)
        if key not in self._cache:
            self._solve_frac(n, d, p, offset)
        return self._cache[key][1]


def solve_p2_real(n, D, q):
    """Budget s_<= (D; a) for rational arrivals.  Returns (size, cells)."""
    solver = RealLinSolver(q)
    D = Fraction(D)
    best = solver.solve(n, D, None, 0)
    cells = _reconstruct(solver, n, D)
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


def lin_candidate(a, D, exact: bool = False, max_calls: int | None = None,
                  upper: int | None = None):
    """Replay-verified real-Lin witness for a budget/exact query, or None.

    Returns (cost, rows) whose replayed delay satisfies the query
    (<= D for budget, == D for exact), or None when the constructor
    fails, exceeds its state budget (the AP2 state space grows
    exponentially with D), or its candidate does not replay to the
    requested delay.  The candidate is NEVER trusted before replay.
    upper: branch-and-bound bound -- totals above upper are pruned; a
    witness is returned when the optimum is <= upper (ties kept).
    """
    from ..cellmap.model import F, evaluate_rows

    a = tuple(F(x) for x in a)
    D = F(D)
    if all(x.denominator == 1 for x in a) and D.denominator == 1:
        # integer profiles: the ORIGINAL integer Lin-DP (fast int
        # arithmetic); the real-rational solver below is our extension
        from .lin_dp import lin_int_candidate

        return lin_int_candidate(a, D, exact=exact, max_calls=max_calls,
                                 upper=upper)
    if not exact:
        # Budget reduction (proved 2026-12-01): s_a^<=(D) = s_b^<=(H) for
        # H = floor(D), b_v = H + ceil(a_v - D); the SAME networks are
        # feasible (o_x(M,b) = H + ceil(o_x(M,a) - D)).  Run the integer
        # Lin-DP on the rounded profile -- same value and witness, 2-4x
        # faster at N >= 16.  NOT valid for exact queries (o_b = H means
        # D-1 < o_a <= D, not o_a = D).
        H = D.numerator // D.denominator
        b = tuple(H + (-((-(av - D).numerator) // (av - D).denominator))
                  for av in a)
        from .lin_dp import lin_int_candidate

        return lin_int_candidate(b, H, exact=False, max_calls=max_calls,
                                 upper=upper)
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
