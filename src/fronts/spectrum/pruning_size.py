"""F/H dynamic programming for minimum pruning-closure sizes.

Implements Theorems 3.2 (exact level) and 3.3 (budget level) of the
colleague's document "Самодостаточное_доказательство_точного_и_бюджетного_
фронтов.md". For a profile ``a`` and an interval ``I`` let

    kappa(leaf) = 0,  kappa((L, R)) = kappa(L) + kappa(R) + |R|

be the size of the pruning closure of a tree (document Lemma 3.1). Then

    F_I(D) = min { kappa(T) : T full ordered binary tree on I,
                              root level D_T(a) = D }   (inf if none),
    H_I(E) = min_{d <= E} F_I(d)                          (budget form),

with base F_[i,i](a_i) = 0, H_[i,i](E) = 0 iff E >= a_i, and the
recurrence over splits I = [i, k] | [k + 1, j], |R| = j - k:

    F_I(D) = min_k (j - k) + min( F_L(D-1) + H_R(D-1),
                                  H_L(D-1) + F_R(D-1) ).

The optima of the document are Q^pr_=(D) = F_J(D) and Q^pr_<=(D) = H_J(D)
for J = [0, N-1]. Levels are exact Fractions; all sizes are integers.
Only levels a_v + r (v in I, 0 <= r < |I|) are enumerated -- a superset
of the achievable root levels, further cut to [G(I), max_v a_v + |I| - 1];
levels with no attaining tree stay absent from the tables (i.e. inf).

Witness trees are recovered from back pointers (split, exact side) and
replayed through spectrum.bitset_dp.pruning_closure_rows and
cellmap.model.evaluate_rows: the replayed network has delay exactly D_T(a)
and size exactly kappa(T) (document Lemma 3.1 + replay theorem).
"""
from __future__ import annotations

from bisect import bisect_right
from fractions import Fraction

from fronts.cellmap.model import F, ceil_fraction

_INF = 10 ** 18  # larger than any kappa (<= N * (N - 1) / 2)


class PruningSizeTables:
    """F/H tables of Thm 3.2-3.3 for one arrival profile.

    Attributes:
        arrivals: tuple of Fraction arrivals.
        n: profile width.
        levels: dict (i, j) -> sorted list of candidate root levels.
        f: dict (i, j) -> {level: int cost}, finite F entries only.
        back: dict (i, j) -> {level: (k, side)}, one realizing split;
            side "L" means left-exact (F_L(D-1) + H_R(D-1)), "R" the
            symmetric budget-left combination.
    """

    def __init__(self, arrivals):
        a = tuple(F(x) for x in arrivals)
        self.arrivals = a
        n = self.n = len(a)
        self.levels: dict[tuple[int, int], list[Fraction]] = {}
        self.f: dict[tuple[int, int], dict[Fraction, int]] = {}
        self.back: dict[tuple[int, int], dict[Fraction, tuple[int, str]]] = {}
        self._pref: dict[tuple[int, int], list[int]] = {}
        self._arg: dict[tuple[int, int], list[int]] = {}
        g: dict[tuple[int, int], Fraction] = {}
        for i in range(n):
            g[(i, i)] = a[i]
        for length in range(1, n + 1):
            for i in range(n - length + 1):
                j = i + length - 1
                if length == 1:
                    self.levels[(i, j)] = [a[i]]
                    self.f[(i, j)] = {a[i]: 0}
                    self.back[(i, j)] = {}
                    self._pref[(i, j)] = [0]
                    self._arg[(i, j)] = [0]
                    continue
                gij = 1 + min(max(g[(i, k)], g[(k + 1, j)])
                              for k in range(i, j))
                g[(i, j)] = gij
                mx = max(a[i:j + 1]) + (j - i)  # max attainable root level
                lv = sorted({a[v] + r
                             for v in range(i, j + 1)
                             for r in range(max(0, ceil_fraction(gij - a[v])),
                                            (mx - a[v]).numerator + 1)})
                self.levels[(i, j)] = lv
                f_ij: dict[Fraction, int] = {}
                bp_ij: dict[Fraction, tuple[int, str]] = {}
                for D in lv:
                    d1 = D - 1
                    best = _INF
                    bk = None
                    for k in range(i, j):
                        c1 = self.f[(i, k)].get(d1, _INF) \
                            + self._h_cost(k + 1, j, d1)
                        c2 = self._h_cost(i, k, d1) \
                            + self.f[(k + 1, j)].get(d1, _INF)
                        cand = (j - k) + (c1 if c1 <= c2 else c2)
                        if cand < best:
                            best = cand
                            bk = (k, "L" if c1 <= c2 else "R")
                    if best < _INF:
                        f_ij[D] = best
                        bp_ij[D] = bk
                self.f[(i, j)] = f_ij
                self.back[(i, j)] = bp_ij
                # prefix minima of f over the sorted candidate levels
                pref: list[int] = []
                arg: list[int] = []
                run, run_i = _INF, 0
                for idx, D in enumerate(lv):
                    c = f_ij.get(D, _INF)
                    if c < run:
                        run, run_i = c, idx
                    pref.append(run)
                    arg.append(run_i)
                self._pref[(i, j)] = pref
                self._arg[(i, j)] = arg

    # ---------------- internal H lookups ----------------

    def _h_cost(self, i: int, j: int, E: Fraction) -> int:
        """H_[i,j](E): prefix-min cost, _INF if no level <= E."""
        lv = self.levels[(i, j)]
        idx = bisect_right(lv, E)
        if idx == 0:
            return _INF
        return self._pref[(i, j)][idx - 1]

    def _h_arglevel(self, i: int, j: int, E: Fraction) -> Fraction | None:
        """A level d <= E with F_[i,j](d) == H_[i,j](E), None if absent."""
        lv = self.levels[(i, j)]
        idx = bisect_right(lv, E)
        if idx == 0 or self._pref[(i, j)][idx - 1] == _INF:
            return None
        return lv[self._arg[(i, j)][idx - 1]]

    # ---------------- public queries ----------------

    def q_exact(self, D) -> int | None:
        """Q^pr_=(D) = F_J(D) for J = [0, N-1]; None if unattained."""
        return self.f[(0, self.n - 1)].get(F(D))

    def q_budget(self, E) -> int | None:
        """Q^pr_<=(E) = H_J(E) for J = [0, N-1]; None if infeasible."""
        c = self._h_cost(0, self.n - 1, F(E))
        return None if c == _INF else c

    # ---------------- witness recovery ----------------

    def witness_tree(self, D, budget: bool = False):
        """Min-size tree attaining F (or H when budget=True) as
        ("leaf", i) / ("node", left, right) tuples."""
        D = F(D)
        if budget:
            d0 = self._h_arglevel(0, self.n - 1, D)
            if d0 is None:
                raise ValueError(f"no tree on [0,{self.n - 1}] with level <= {D}")
        elif D not in self.f[(0, self.n - 1)]:
            raise ValueError(f"level {D} not attained on [0,{self.n - 1}]")
        else:
            d0 = D
        return self._witness_f(0, self.n - 1, d0)

    def _witness_f(self, i: int, j: int, D: Fraction):
        if i == j:
            return ("leaf", i)
        k, side = self.back[(i, j)][D]
        if side == "L":
            left = self._witness_f(i, k, D - 1)
            dR = self._h_arglevel(k + 1, j, D - 1)
            right = self._witness_f(k + 1, j, dR)
        else:
            dL = self._h_arglevel(i, k, D - 1)
            left = self._witness_f(i, k, dL)
            right = self._witness_f(k + 1, j, D - 1)
        return ("node", left, right)


# ---------------- module-level convenience API ----------------

_CACHE: dict[tuple[Fraction, ...], PruningSizeTables] = {}


def _tables(arrivals) -> PruningSizeTables:
    key = tuple(F(x) for x in arrivals)
    tab = _CACHE.get(key)
    if tab is None:
        tab = PruningSizeTables(key)
        _CACHE[key] = tab
    return tab


def pruning_size_tables(arrivals) -> PruningSizeTables:
    """F/H tables (Thm 3.2-3.3) for ``arrivals``; memoized per profile."""
    return _tables(arrivals)


def q_exact(arrivals, D) -> int | None:
    """Q^pr_=(D): min pruning-closure size at exact level D."""
    return _tables(arrivals).q_exact(D)


def q_budget(arrivals, E) -> int | None:
    """Q^pr_<=(E): min pruning-closure size at level <= E."""
    return _tables(arrivals).q_budget(E)


def finite_exact_levels(arrivals) -> list[Fraction]:
    """All D with Q^pr_=(D) < inf, over the full interval (sorted).

    Runtime invariant for unvalidated widths: this set must be a subset
    of the exact spectrum A(J) -- closure trees are realizable trees."""
    tab = _tables(arrivals)
    return sorted(tab.f[(0, len(tuple(arrivals)) - 1)].keys())


def witness_tree(arrivals, D, budget: bool = False):
    """Back-pointer witness tree of q_exact/q_budget (Thm 3.2-3.3)."""
    return _tables(arrivals).witness_tree(D, budget=budget)
