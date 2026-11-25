"""Fast G_v DP: critical-leaf min-delay table and the explicit spectrum.

    G_v([i,j]) = min { D_T : leaf v is critical in T on [i,j] }   (infty if none)

Correct recursion (with the dominance feasibility condition and the
lattice correction; the version without the dominance condition assigns
finite G_v to "dumb" leaves, and the version without the lattice
correction underestimates when G(other) falls strictly between two
achievable v-critical delays — cf. scripts/verify_Gv.py):

    G_v([v,v]) = a_v
    G_v([i,j]) = 1 + min
        k >= v, G_v([i,k]) < inf, G([k+1,j]) <= a_v + (k-i):
            max(G_v([i,k]), a_v + ceil((G([k+1,j]) - a_v) / unit))
        k <  v, G_v([k+1,j]) < inf, G([i,k])   <= a_v + (j-k-1):
            max(G_v([k+1,j]), a_v + ceil((G([i,k])   - a_v) / unit))

The lifted term a_v + ceil((G(other) - a_v)/unit) is the cheapest
achievable v-critical delay dominating the sibling branch: achievable
critical delays are exactly a_v + d, d integer in [min R_v, |branch|-1]
(intervalness theorem), so the cheapest one that is >= G(other) is G(other)
rounded up to the lattice a_v + Z * unit.

Speed: O(N^3 log N) via monotonicity. G_v([i,k],v) is nondecreasing in k
(interval extension: delete the new leaf, contract the unary vertex —
v stays critical and the delay does not increase), while G([k+1,j]) is
nonincreasing in k; hence each max() is unimodal and the minimum over the
(feasibility-restricted) cut range sits at the crossing of the two
sequences, found by binary search. Feasibility is itself monotone:
k >= v:  G([k+1,j]) - k*unit <= a_v - i*unit            (LHS nonincreasing)
k <  v:  G([i,k])   + k*unit <= a_v + (j-1)*unit        (LHS nondecreasing)
so the feasible range is a suffix (case k >= v) or prefix (case k < v).

Theorem (intervalness, colleague): R_v(I) is empty or the full integer
segment [G_v(I) - a_v, |I| - 1]. Therefore the exact spectrum is the union
of ladders, no bitset DP needed:

    A(I) = | union over v with G_v(I) < inf of
             { a_v + d : ceil(G_v(I) - a_v) <= d <= |I| - 1 }

Everything is integer-scaled: arrivals A[v]/unit, levels integers.
Requires max scaled level < INF.
"""
from __future__ import annotations

from fractions import Fraction

INF = 1 << 62


def g_table(A: list[int], unit: int) -> list[list[int]]:
    """Min-level DP with binary search on the crossing point (as in
    residual_check.g_table_fast: G(i,k) nondecreasing in k,
    G(k+1,j) nonincreasing in k)."""
    n = len(A)
    G = [[0] * n for _ in range(n)]
    for i in range(n):
        G[i][i] = A[i]
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            lo, hi = i, j - 1
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if G[i][mid] <= G[mid + 1][j]:
                    lo = mid
                else:
                    hi = mid - 1
            best = G[i][lo] if G[i][lo] >= G[lo + 1][j] else G[lo + 1][j]
            if lo + 1 <= j - 1:
                v = G[i][lo + 1] \
                    if G[i][lo + 1] >= G[lo + 2][j] else G[lo + 2][j]
                if v < best:
                    best = v
            G[i][j] = unit + best
    return G


def gv_table_fast(A: list[int], unit: int) -> tuple[list[list[int]], list]:
    """G table and G_v rows. Returns (G, gv) where gv[i][j] is a list of
    length j-i+1 indexed by (v-i); INF marks incapable leaves."""
    n = len(A)
    G = g_table(A, unit)
    gv = [[None] * n for _ in range(n)]
    for v in range(n):
        gv[v][v] = [A[v]]
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            row = [INF] * length
            Gi = G[i]
            gvv_i = gv[i]
            for v in range(i, j + 1):
                av_v = A[v]
                best = INF
                # case 1: v in left branch, k in [v, j-1]
                if v < j:
                    # feasibility: first k with G[k+1][j] - k*unit <= av_v - i*unit
                    bound = av_v - i * unit
                    lo, hi = v, j - 1
                    if G[j][j] - (j - 1) * unit <= bound:
                        while lo < hi:
                            mid = (lo + hi) // 2
                            if G[mid + 1][j] - mid * unit <= bound:
                                hi = mid
                            else:
                                lo = mid + 1
                        k0 = lo
                        # Gv[i][k][v] is INF on a prefix (capability is
                        # monotone under interval extension), then finite
                        # nondecreasing; G[k+1][j] is nonincreasing. On the
                        # finite region q(k) = [a_k <= b_k] is T*F*, so the
                        # crossing search runs over [kf, j-1] only.
                        a_last = gvv_i[j - 1][v - i] \
                            if gvv_i[j - 1] is not None else INF
                        if a_last < INF:
                            # lattice lift of b: c(k) = a_v + ceil((b-a_v)/u)
                            # is nonincreasing in k, so q = [a_k <= c_k] is
                            # T*F* on the finite region [kf, j-1]
                            lo, hi = v, j - 1
                            while lo < hi:
                                mid = (lo + hi) // 2
                                gvrow = gvv_i[mid]
                                if gvrow is not None and \
                                        gvrow[v - i] < INF:
                                    hi = mid
                                else:
                                    lo = mid + 1
                            kf = lo
                            b = G[kf + 1][j]
                            c = av_v + unit * (-((av_v - b) // unit))
                            if gvv_i[kf][v - i] <= c:
                                lo, hi = kf, j - 1
                                while lo < hi:
                                    mid = (lo + hi + 1) // 2
                                    b = G[mid + 1][j]
                                    c = av_v + unit * (-((av_v - b) // unit))
                                    if gvv_i[mid][v - i] <= c:
                                        lo = mid
                                    else:
                                        hi = mid - 1
                                cross = lo
                            else:
                                cross = kf - 1
                            for k in (k0, cross, cross + 1):
                                if k < k0 or k > j - 1:
                                    continue
                                gvrow = gvv_i[k]
                                a = gvrow[v - i] if gvrow is not None \
                                    else INF
                                if a >= INF:
                                    continue
                                b = G[k + 1][j]
                                c = av_v + unit * (-((av_v - b) // unit))
                                cand = a if a >= c else c
                                if cand < best:
                                    best = cand
                # case 2: v in right branch, k in [i, v-1]
                if v > i:
                    bound = av_v + (j - 1) * unit
                    lo, hi = i, v - 1
                    if Gi[i] + i * unit <= bound:
                        while lo < hi:
                            mid = (lo + hi + 1) // 2
                            if Gi[mid] + mid * unit <= bound:
                                lo = mid
                            else:
                                hi = mid - 1
                        k1 = lo
                        # gv[k+1][j][v] is finite on a prefix in k (the
                        # subinterval shrinks as k grows) then INF; G[i][k]
                        # is nondecreasing. q(k) = [a_k <= b_k] is T*F* on
                        # [i, klf].
                        gcol0 = gv[i + 1][j]
                        if gcol0 is not None and gcol0[v - i - 1] < INF:
                            lo, hi = i, v - 1
                            while lo < hi:
                                mid = (lo + hi + 1) // 2
                                gcol = gv[mid + 1][j]
                                if gcol is not None and \
                                        gcol[v - mid - 1] < INF:
                                    lo = mid
                                else:
                                    hi = mid - 1
                        klf = lo
                        # effective region: [i, K], K = min(k1, klf); h2 =
                        # max(b, c) with b nonincreasing, c nondecreasing:
                        # b-side (k < k*) decreasing, c-side (k >= k*)
                        # increasing, k* = first k with b <= c; min at
                        # {k*-1, k*}, or at K when no such k exists.
                        K = k1 if k1 < klf else klf
                        kstar = None
                        gcol = gv[K + 1][j]
                        bK = gcol[v - K - 1] if gcol is not None else INF
                        cK = av_v + unit * (-((av_v - Gi[K]) // unit))
                        if bK <= cK:
                            lo, hi = i, K
                            while lo < hi:
                                mid = (lo + hi) // 2
                                gcol = gv[mid + 1][j]
                                b = gcol[v - mid - 1] \
                                    if gcol is not None else INF
                                c = av_v + \
                                    unit * (-((av_v - Gi[mid]) // unit))
                                if b <= c:
                                    hi = mid
                                else:
                                    lo = mid + 1
                            kstar = lo
                        for k in (K,) if kstar is None else (kstar - 1, kstar):
                            if k < i or k > K:
                                continue
                            gcol = gv[k + 1][j]
                            b = gcol[v - k - 1] if gcol is not None \
                                else INF
                            if b >= INF:
                                continue
                            c = av_v + unit * (-((av_v - Gi[k]) // unit))
                            cand = b if b >= c else c
                            if cand < best:
                                best = cand
                if best < INF:
                    row[v - i] = best + unit
            gv[i][j] = row
    return G, gv


def gv_table_tight(A: list[int], unit: int) -> tuple[list[list[int]], list]:
    """Same tables as gv_table_fast via the plain O(N^4) recurrence.

    In pure Python this wins for all practical N: one pass over cuts per
    (interval, leaf) with a tiny inner body beats several binary searches
    per state until N ~ 600 (measured: 8s vs 119s at N=200 for the
    bsearch variant). The bsearch variant documents the O(N^3 log N)
    structure and is the right shape for a C port.
    """
    n = len(A)
    G = g_table(A, unit)
    gv = [[None] * n for _ in range(n)]
    for v in range(n):
        gv[v][v] = [A[v]]
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            row = [INF] * length
            Gi = G[i]
            gvi = gv[i]
            for v in range(i, j + 1):
                av = A[v]
                vi = v - i
                best = INF
                # case 1: v in the left branch, cut k in [v, j-1]
                for k in range(v, j):
                    grow = gvi[k]
                    if grow is None:
                        continue
                    a = grow[vi]
                    if a >= INF:
                        continue
                    b = G[k + 1][j]
                    if b > av + (k - i) * unit:
                        continue
                    c = av + unit * (-((av - b) // unit))
                    cand = a if a >= c else c
                    if cand < best:
                        best = cand
                # case 2: v in the right branch, cut k in [i, v-1]
                for k in range(i, v):
                    gcol = gv[k + 1][j]
                    if gcol is None:
                        continue
                    b = gcol[v - k - 1]
                    if b >= INF:
                        continue
                    a = Gi[k]
                    if a > av + (j - k - 1) * unit:
                        continue
                    c = av + unit * (-((av - a) // unit))
                    cand = b if b >= c else c
                    if cand < best:
                        best = cand
                if best < INF:
                    row[vi] = best + unit
            gv[i][j] = row
    return G, gv


def ladders(gv_row: list[int], A: list[int], unit: int, i: int, j: int):
    """Per-leaf integer depth ranges: (v, d_lo, d_hi) with
    R_v = { d : d_lo <= d <= d_hi } (empty rows omitted; d_hi = j - i)."""
    m = j - i + 1
    out = []
    for idx, gv_v in enumerate(gv_row):
        if gv_v >= INF:
            continue
        lo = gv_v - A[i + idx]
        d0 = -(-lo // unit)  # ceil((G_v - a_v) / 1) in integer units
        out.append((i + idx, max(0, d0), m - 1))
    return out


def ladder_levels(lads, A: list[int], unit: int):
    """Materialize spectrum levels as Fractions from ladder ranges."""
    out = set()
    for v, d0, d1 in lads:
        for d in range(d0, d1 + 1):
            out.add(Fraction(A[v] + d * unit, unit))
    return out
