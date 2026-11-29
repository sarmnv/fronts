"""r=0 witness constructor for intermediate equality-zone points.

For an intermediate delay D (strictly between consecutive
equality-lattice points) put C = ceil(f(a) - D).  The proven Snir-type
lower bound (prop. eqintermediate) gives s_=(D) >= f - D_j = C, where
D_j is the lattice point below D.  Hence ANY network of size C with
delay exactly D certifies the point: lower bound + replay, no LP and
no exhaustive search.

By the q-structure of optima such a network is the canonical network
of a tree T with

    D_T(a) = D   (tree level)      and      d_T(0) = 2N - 2 - C,

and the canonical-network cost identity B_T = 2N - 2 - d_T(0) holds
for every tree.  Both quantities decompose over leaf intervals:

    level(T) = 1 + max(level(left), level(right)),   leaf i: a_i
    d_T(0)   = 1 + d_left(0),                        leaf: 0

so reachability of the state (D, 2N-2-C) is decided by interval DP
over (level, left-depth) pairs -- polynomially many states, since all
levels lie in {a_v + k}, |{a_v + k}| <= N^2, and levels above D are
discarded.

Trees of a reachable state are then enumerated lazily and each
candidate is replay-verified (cost == C and delay == D on the ORIGINAL
profile): the state does not see the canonical-network delay E_T, and
E_T = D is exactly the remaining witness condition (report §8b-§8c).
The enumeration is capped by ``max_tries``; the cap affects only
completeness of the SEARCH, never soundness -- an accepted witness is
always replay-checked, and a miss simply defers the point to the
general oracle.

Empirical status (docs/report_intermediate_points.md): witnesses found
for 1179/1179 formula points of the certified datasets (N <= 16),
median ~milliseconds per point.
"""
from __future__ import annotations

import math
from fractions import Fraction

from ..cellmap.model import evaluate_rows, tree_to_rows
from ..thresholds import snir_f

SOURCE = "tree_r0_witness"


def _reach_sets(p: tuple[Fraction, ...], D: Fraction):
    """Interval DP: reach[l][r] = {(level, left_depth)} with level <= D."""
    n = len(p)
    reach = [[None] * n for _ in range(n)]
    for i in range(n):
        reach[i][i] = {(p[i], 0)} if p[i] <= D else set()
    for length in range(2, n + 1):
        for lo in range(0, n - length + 1):
            hi = lo + length - 1
            st = set()
            for k in range(lo + 1, hi + 1):
                L, R = reach[lo][k - 1], reach[k][hi]
                if not L or not R:
                    continue
                rlevels = {rl for rl, _ in R}
                rmax = max(rlevels)
                for ll, lh in L:
                    ld = 1 + lh
                    if ll >= rmax:
                        if 1 + ll <= D:
                            st.add((1 + ll, ld))
                    else:
                        if 1 + ll <= D:
                            st.add((1 + ll, ld))
                        for rl in rlevels:
                            if ll < rl and 1 + rl <= D:
                                st.add((1 + rl, ld))
            reach[lo][hi] = st
    return reach


def _trees_of_state(reach, p, D, h_star):
    """Lazy enumeration of all trees with level D and d_T(0) = h_star."""
    n = len(p)

    def gen(lo, hi, lv, h):
        if lo == hi:
            yield None
            return
        need = lv - 1
        for k in range(lo + 1, hi + 1):
            L, R = reach[lo][k - 1], reach[k][hi]
            l_eq = (need, h - 1) in L
            l_lt = [(ll, lh) for ll, lh in L if lh == h - 1 and ll < need]
            r_le = [(rl, rh) for rl, rh in R if rl <= need]
            r_eq = [(rl, rh) for rl, rh in R if rl == need]
            if l_eq and r_le:
                for rt_state in r_le:
                    for lt in gen(lo, k - 1, need, h - 1):
                        for rt in gen(k, hi, *rt_state):
                            yield (k, lt, rt)
            if l_lt and r_eq:
                for lt_state in l_lt:
                    for rt_state in r_eq:
                        for lt in gen(lo, k - 1, *lt_state):
                            for rt in gen(k, hi, *rt_state):
                                yield (k, lt, rt)

    yield from gen(0, n - 1, D, h_star)


def _rows_of_tree(tree, n):
    cells = set()

    def walk(t, lo, hi):
        if t is None:
            return
        k, lt, rt = t
        cells.add((lo, hi))
        walk(lt, lo, k - 1)
        walk(rt, k, hi)

    walk(tree, 0, n - 1)
    per_row = [set() for _ in range(n)]
    for u, v in cells:
        per_row[v].add((u, v))
    return tree_to_rows(n, per_row)


def r0_witness(a, D, *, max_tries: int = 50_000):
    """Witness of size ceil(f(a) - D) with delay exactly D, or None.

    Returns (rows, C) on success.  None means "no witness found within
    the enumeration cap (or the state is unreachable)" -- it is NOT a
    proof of r >= 1 unless the enumeration was exhausted, which the
    caller cannot distinguish; uncertified points must go to the
    general oracle either way.
    """
    p = tuple(Fraction(x) for x in a)
    n = len(p)
    D = Fraction(D)
    C = math.ceil(snir_f(p) - D)
    h_star = 2 * n - 2 - C
    if not (0 <= h_star <= n - 1):
        return None
    reach = _reach_sets(p, D)
    if (D, h_star) not in reach[0][n - 1]:
        return None
    tries = 0
    for tree in _trees_of_state(reach, p, D, h_star):
        tries += 1
        if tries > max_tries:
            return None
        rows = _rows_of_tree(tree, n)
        cost, outputs, _ = evaluate_rows(rows, p)
        if cost == C and max(outputs) == D:
            return rows, C
    return None
