"""Intermediate-zone points via the q-hypothesis -- UNPROVEN.

HYPOTHESIS (zonal, theorist 2026-11-28): for intermediate delays
D_j < D < D_{j+1} (consecutive equality-lattice points),

    s_=(D) = q(a,D) = min_{T : D_T(a) = D}  B_T + ceil(E_T - D),

where T ranges over ordered full binary trees with N leaves,
B_T = 2N - 2 - d_T(0), M_T is the canonical network of T and
E_T = D(M_T, a).

Empirical status: validated exhaustively (full network AND full tree
enumeration) on 154 reachable intermediate points, N = 6..8, no
counterexample; both lemma directions (C)/(L)/(U) certificate-clean.
This is NOT a theorem.  Every returned point is therefore
certified=False, source="intermediate_q_hypothesis"; use for
engineering and for hypothesis hunting, not as certified front data.

Reachability side-hypothesis (also validated 234/234): D is achievable
iff some tree has D_T(a) = D; unreachable candidates yield no point.

Witnesses: for a q-minimizer with K_T = ceil(E_T - D) = 0 the canonical
base M_T already has delay D (replay-verified) and is returned.  For
K_T > 0 an augmentation of exactly K_T cells exists (validated on all
5 known augmentation points) but the constructive one-step repair is
still a proof project; ``with_witnesses=True`` therefore falls back to
an exact superset search over all networks (feasible only for small N)
and marks the witness source accordingly.

Cost: Catalan-many trees per point -- exponential in N.  Guarded by
``max_n`` (default 10: 4862 trees per point) and ``max_trees``.
"""
from __future__ import annotations

from fractions import Fraction

from ..cellmap.model import (
    F, ceil_fraction, evaluate_rows, tree_to_rows,
)
from ..classify import classify
from ..build import FrontPoint

HYP = "intermediate_q_hypothesis"


# ------------------------------------------------------------ tree shapes

def _gen_shapes(lo: int, hi: int):
    """All ordered full binary tree shapes over leaves lo..hi.

    Shape: (split_k, left, right), leaf == None.  Hashable -> memoizable.
    """
    if lo == hi:
        return (None,)
    out = []
    for k in range(lo + 1, hi + 1):
        for left in _gen_shapes(lo, k - 1):
            for right in _gen_shapes(k, hi):
                out.append((k, left, right))
    return tuple(out)


def _cells(shape, lo, hi, _cache: dict):
    """Cell set frozenset[(u,v)] of a (sub)tree shape."""
    key = (shape, lo, hi)
    if key in _cache:
        return _cache[key]
    if shape is None:
        res = frozenset()
    else:
        k, left, right = shape
        res = (_cells(left, lo, k - 1, _cache)
               | _cells(right, k, hi, _cache)
               | frozenset({(lo, hi)}))
    _cache[key] = res
    return res


def _level(shape, a, lo, hi, _lvl_cache: dict) -> Fraction:
    """Root level D of the (sub)tree on a[lo..hi]."""
    key = (shape, lo, hi)
    if key in _lvl_cache:
        return _lvl_cache[key]
    if shape is None:
        res = a[lo]
    else:
        k, left, right = shape
        res = 1 + max(_level(left, a, lo, k - 1, _lvl_cache),
                      _level(right, a, k, hi, _lvl_cache))
    _lvl_cache[key] = res
    return res


def _canonical_rows(cells, n):
    per_row = [set() for _ in range(n)]
    for u, v in cells:
        per_row[v].add((u, v))
    return tree_to_rows(n, per_row)


# ------------------------------------------------------------------- main

def intermediate_q_points(a, *, with_witnesses: bool = False,
                          max_n: int = 10,
                          max_trees: int = 500_000) -> list[FrontPoint]:
    """Intermediate-zone exact points under the q-hypothesis.

    Returns FrontPoints for every ACHIEVABLE candidate D = a_v + k
    strictly between consecutive lattice points D_j, D_{j+1}:
    D, size = q(a,D), certified=False, source=HYP.
    Witnesses: canonical base when K_T = 0 (always, replay-checked);
    for K_T > 0 only when with_witnesses and n <= 8 (exact superset
    search; witness source "...+augmentation_search").
    """
    p = tuple(F(x) for x in a)
    n = len(p)
    if n > max_n:
        raise ValueError(
            f"intermediate_q_points: N={n} > max_n={max_n}; the tree "
            f"enumeration is exponential (Catalan), raise the guard "
            f"consciously")
    zm = classify(p)
    lattice = zm.equality_lattice
    spec = set(zm.delays)

    candidates = set()
    for d_lo, d_hi in zip(lattice, lattice[1:]):
        for v in range(n):
            for k in range(n):
                d = p[v] + k
                if d_lo < d < d_hi:
                    candidates.add(d)

    shapes = _gen_shapes(0, n - 1)
    if len(shapes) > max_trees:
        raise ValueError(f"{len(shapes)} tree shapes > max_trees={max_trees}")

    cells_cache: dict = {}
    lvl_cache: dict = {}
    pts: list[FrontPoint] = []
    for D in sorted(candidates):
        best = None            # (value, cells, rowsT, K_T, E_T)
        for shape in shapes:
            if _level(shape, p, 0, n - 1, lvl_cache) != D:
                continue
            cells = _cells(shape, 0, n - 1, cells_cache)
            rowsT = _canonical_rows(cells, n)
            cost, outputs, _ = evaluate_rows(rowsT, p)
            eT = max(outputs)
            K = ceil_fraction(eT - D)
            val = cost + K
            if best is None or val < best[0]:
                best = (val, cells, rowsT, K, eT)
        if best is None:
            continue           # unreachable: T_D empty (side-hypothesis)
        val, cells, rowsT, K, eT = best
        witness = None
        wsrc = ""
        if K == 0:
            witness = tuple(rowsT)
            wsrc = "+canonical_base"
        elif with_witnesses:
            if n > 8:
                raise ValueError(
                    "augmentation witness search needs all_networks; "
                    "supported for n <= 8 only")
            from ..cellmap import all_networks
            maskT = 0
            for u, v in cells:
                maskT |= 1 << (v * n + u)
            bestw = None
            for rows in all_networks(n):
                cost, outputs, _ = evaluate_rows(list(rows), p)
                if max(outputs) != D:
                    continue
                mask = 0
                for x in range(n):
                    for y in range(x + 1):
                        if (rows[x] >> y) & 1:
                            mask |= 1 << (x * n + y)
                if (mask & maskT) == maskT and \
                        (bestw is None or cost < bestw[0]):
                    bestw = (cost, tuple(rows))
            if bestw is not None and bestw[0] == val:
                witness = bestw[1]
                wsrc = "+augmentation_search"
        pts.append(FrontPoint(
            D=D, size=val, certified=False, source=HYP + wsrc,
            status=(f"HYPOTHESIS q=s_= (zonal, unproven; validated "
                    f"N<=8 exhaustive); K_T={K}, E_T={eT}"),
            witness=witness, mode="exact"))
    return pts
