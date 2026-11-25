"""Weighted interval dynamic programming: the separation oracle.

Two entry points share the same recurrences (paper Sec. III-B):

- ``LevelSets`` + ``fast_weighted_min`` -- float-level version used inside
  constraint generation. Candidate levels on each interval are precomputed
  once per (profile, budget) and merged with a two-pointer scan.
- ``exact_weighted_min`` -- Fraction-level version used by the rational
  replay: it is the definition of "minimum charged cost of a tree on
  [0, x] with root level at most D", evaluated in exact arithmetic.
"""
from __future__ import annotations

from fractions import Fraction

EPS = 1e-9
INF = float("inf")

# Float path works in integer micro-units (1 unit = 1e-6 of a level):
# level lists never touch Fraction/float conversions after this scale.
SCALE = 10 ** 6


class LevelSets:
    """Snapped candidate levels per interval for a (profile, budget)."""

    def __init__(self, arrivals, D):
        self.a = tuple(int(round(float(Fraction(x)) * SCALE)) for x in arrivals)
        self.n = len(self.a)
        self.D = int(round(float(Fraction(D)) * SCALE))
        self._build()

    def _build(self):
        n, a, D = self.n, self.a, self.D
        eps = 1  # 1e-6 in scale units
        lev = [[None] * n for _ in range(n)]
        for u in range(n):
            lev[u][u] = [a[u]] if a[u] <= D + eps else []
        for length in range(2, n + 1):
            for u in range(n - length + 1):
                v = u + length - 1
                acc = set()
                for z in range(u + 1, v + 1):
                    L, R = lev[u][z - 1], lev[z][v]
                    if not L or not R:
                        continue
                    mnL, mnR = L[0], R[0]
                    i = j = 0
                    nl, nr = len(L), len(R)
                    while i < nl or j < nr:
                        if j >= nr or (i < nl and L[i] <= R[j]):
                            s = L[i]
                            i += 1
                            ok = mnR <= s
                        else:
                            s = R[j]
                            j += 1
                            ok = mnL <= s
                        if ok:
                            l = SCALE + s
                            if l <= D + eps:
                                acc.add(l)
                lev[u][v] = sorted(acc)
        self.lev = lev
        self.lidx = [[({lvl: k for k, lvl in enumerate(lst)}
                       if lst is not None else None) for lst in row]
                     for row in lev]


def fast_weighted_min(ls: LevelSets, x, iidx, weights, root_k=None):
    """Minimum charged cost of a tree on [0, x], root level <= D.

    Returns (cost, mask) with mask over interval indices, or (INF, None).
    If root_k is given, the root level is forced to ls.lev[0][x][root_k]
    (exact-delay separation for the critical output).
    """
    lev, lidx = ls.lev, ls.lidx
    get = weights.get
    memo = {}

    def table(u, v):
        if u == v:
            return ([0.0], None) if lev[u][u] else ([], None)
        hit = memo.get((u, v))
        if hit is not None:
            return hit
        Ls = lev[u][v]
        m = len(Ls)
        if m == 0:
            memo[(u, v)] = ([], None)
            return [], None
        costs = [INF] * m
        choice = [None] * m
        w = get((x, (u, v)), 0.0)
        lid = lidx[u][v]
        for z in range(u + 1, v + 1):
            lt, _ = table(u, z - 1)
            rt, _ = table(z, v)
            if not lt or not rt:
                continue
            Lk, Rk = lev[u][z - 1], lev[z][v]
            nl, nr = len(Lk), len(Rk)
            i = j = 0
            minL = minR = INF
            minL_lvl = minR_lvl = None
            while i < nl or j < nr:
                s = Lk[i] if (i < nl and (j >= nr or Lk[i] <= Rk[j])) \
                    else Rk[j]
                c_l = lt[i] if (i < nl and Lk[i] == s) else INF
                c_r = rt[j] if (j < nr and Rk[j] == s) else INF
                while i < nl and Lk[i] <= s:
                    if lt[i] < minL:
                        minL = lt[i]
                        minL_lvl = Lk[i]
                    i += 1
                while j < nr and Rk[j] <= s:
                    if rt[j] < minR:
                        minR = rt[j]
                        minR_lvl = Rk[j]
                    j += 1
                v1 = c_l + minR
                v2 = minL + c_r
                val = v1 if v1 <= v2 else v2
                if val >= INF:
                    continue
                k = lid.get(SCALE + s)
                if k is None:
                    continue
                total = val + w
                if total < costs[k]:
                    costs[k] = total
                    choice[k] = (z, s, minR_lvl) if v1 <= v2 \
                        else (z, minL_lvl, s)
        memo[(u, v)] = (costs, choice)
        return costs, choice

    costs, choice = table(0, x)
    if not costs:
        return INF, None
    if root_k is not None:
        if root_k >= len(costs) or costs[root_k] >= INF:
            return INF, None
        k = root_k
    else:
        k = min(range(len(costs)), key=costs.__getitem__)
        if costs[k] >= INF:
            return INF, None
    mask = 0

    def build(u, v, lvl):
        nonlocal mask
        if u == v:
            return
        _, ch = memo[(u, v)]
        z, ll, rl = ch[lidx[u][v][lvl]]
        mask |= 1 << iidx[u, v]
        build(u, z - 1, ll)
        build(z, v, rl)

    build(0, x, ls.lev[0][x][k])
    return costs[k], mask


def realizable_cells(a_int, D_int, x, wdense, iidx, min_a):
    """Cells (u,v) that appear in at least one budget-feasible tree on
    [0,x].  Computed with one zero-weight depth-DP pass: G[([u,v],d)] is
    finite iff a feasible subtree exists.  Dead cells (never realizable)
    get w_{x,I} = 0 forced, so the LP can drop the variable and its
    capacity-row entries entirely (plan 1.7, colleague note item 3).
    """
    import numpy as np

    n = len(a_int)
    maxd = (D_int - min_a[x]) // SCALE
    if maxd < 0:
        return set()
    stride = maxd + 1
    G = np.full(n * n * stride, 1e300, dtype=np.float64)
    cz = np.full(n * n * stride, -1, dtype=np.int64)
    _wmin_depth_kernel(n, x, SCALE, D_int, a_int, wdense, min_a, maxd,
                       G, cz, -1, -1)
    out = set()
    for (u, v) in iidx:
        if v > x:
            continue
        base = (u * n + v) * stride
        if min(G[base:base + stride]) < 1e300:
            out.add((u, v))
    return out


def fast_weighted_min_depth(a_int, D_int, x, wdense, iidx, min_a, pin=None):
    """Depth-based weighted-min DP: alternative to fast_weighted_min.

    State ([u,v], d) = minimum charged cost of a subtree on [u,v] whose root
    sits at absolute depth d; both children sit at depth d+1, so there is no
    level coupling, no max-link and no prefix-min merge.  A leaf u at depth d
    is feasible iff a_u + d <= D.  The cost equals the level-based DP value
    (same tree-weight sum); only the state space differs: O(N^3) states and
    O(N^4) transitions per output.

    pin: optional (leaf, depth) for the critical-pair exact formulation
    (plan Stage 2, sup:eq:exactlp pair form): leaf ``leaf`` is allowed only
    at absolute depth ``depth`` (= D - a_leaf), every other leaf obeys the
    deadline.  A feasible tree then has root level exactly D, so the answer
    is the single state G[([0,x], 0) -- no min over root depths (deeper
    roots would understate the leaf's path depth and leave the pinned
    family).

    a_int/D_int: integer micro-units (same SCALE as LevelSets); depth d is a
    plain integer edge count, one level = SCALE micro-units.  wdense:
    float64 (n, n) with wdense[u, v] = w[x, (u, v)]; min_a: prefix minima of
    a_int over [0, x] for the depth-range bound d <= (D - min a)/SCALE.

    Returns (cost, mask) with mask over interval indices, or (INF, None).
    """
    import numpy as np

    n = len(a_int)
    maxd = (D_int - min_a[x]) // SCALE
    if maxd < 0:
        return INF, None
    stride = maxd + 1
    G = np.full(n * n * stride, 1e300, dtype=np.float64)
    cz = np.full(n * n * stride, -1, dtype=np.int64)
    pin_leaf, pin_depth = (-1, -1) if pin is None else pin
    best = _wmin_depth_kernel(n, x, SCALE, D_int, a_int, wdense, min_a, maxd,
                              G, cz, pin_leaf, pin_depth)
    if best >= 1e300:
        return INF, None
    mask = 0

    def build(u, v, d):
        nonlocal mask
        if u == v:
            return
        base = (u * n + v) * stride + d
        mask |= 1 << iidx[u, v]
        z = int(cz[base])
        build(u, z - 1, d + 1)
        build(z, v, d + 1)

    if pin is not None:
        build(0, x, 0)
    else:
        g0 = G[(0 * n + x) * stride:(0 * n + x) * stride + stride]
        build(0, x, int(np.argmin(g0)))
    return best, mask


def fast_weighted_min_nb(ls, x, wdense, iidx, root_val=None):
    """Numba fast path for fast_weighted_min.

    ls: LevelSets with integer scale-unit levels; wdense: float64 (n, n)
    with wdense[u, v] = w[x, (u, v)].  Returns (cost, mask) or (INF, None).
    """
    import numpy as np

    n = ls.n
    lev = ls.lev
    offs = np.zeros(n * n + 1, dtype=np.int64)
    total = 0
    for u in range(n):
        for v in range(u, n):
            total += len(lev[u][v])
    levels = np.empty(total, dtype=np.int64)
    costs_out = np.full(total, 1e300, dtype=np.float64)
    cz = np.full(total, -1, dtype=np.int64)
    cli = np.full(total, -1, dtype=np.int64)
    cri = np.full(total, -1, dtype=np.int64)
    pos = 0
    for iv in range(n * n):
        offs[iv] = pos
        u, v = divmod(iv, n)
        if v < u:
            continue
        lst = lev[u][v]
        m = len(lst)
        if m:
            levels[pos:pos + m] = lst
            if u == v:
                costs_out[pos] = 0.0
            pos += m
    offs[n * n] = pos
    has_root = root_val is not None
    rv = root_val if has_root else 0
    best = _wmin_kernel(n, x, SCALE, offs, levels, wdense, rv, has_root,
                        costs_out, cz, cli, cri)
    if best >= 1e300:
        return INF, None
    mask = 0

    def build(u, v, lvl_val):
        nonlocal mask
        if u == v:
            return
        k = ls.lidx[u][v][lvl_val]
        base = offs[u * n + v] + k
        z = cz[base]
        mask |= 1 << iidx[u, v]
        build(u, z - 1, int(cli[base]))
        build(z, v, int(cri[base]))

    root_list = lev[0][x]
    if not root_list:
        return INF, None
    if has_root:
        k0 = root_list.index(root_val)
    else:
        k0 = min(range(len(root_list)),
                 key=lambda k: costs_out[offs[x] + k])
    build(0, x, root_list[k0])
    return best, mask



# ---------------------------------------------------------------- numba core
try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    HAVE_NUMBA = False


if HAVE_NUMBA:
    @njit(cache=True)
    def _wmin_depth_kernel(n, x, scale, D, a, wdense, min_a, maxd, G, cz,
                           pin_leaf, pin_depth):
        """Bottom-up depth-DP over intervals on [0, x].

        Interval id = u * n + v (u <= v <= x); state ([u,v], d) lives at
        G[(u*n+v)*stride + d] with stride = maxd+1.  Leaf u at depth d is
        free iff a[u] + d*scale <= D (one level = scale micro-units), unless
        u == pin_leaf, which is free only at d == pin_depth (critical-pair
        pin).  Internal state takes both children at depth d+1, so the split
        choice cz is the only backpointer needed.  Returns min_d
        G[([0,x], d)] or +inf; with a pin the caller uses only the d=0
        entry (see fast_weighted_min_depth)."""
        INF = 1e300
        stride = maxd + 1
        for u in range(x + 1):
            base = (u * n + u) * stride
            for d in range(maxd + 1):
                if u == pin_leaf:
                    G[base + d] = 0.0 if d == pin_depth else INF
                else:
                    G[base + d] = 0.0 if a[u] + d * scale <= D else INF
        for length in range(2, x + 2):
            for u in range(0, x - length + 2):
                v = u + length - 1
                iv = (u * n + v) * stride
                # valid (loose) depth bound: prefix min to v is <= min over
                # [u,v], so (D - min_a[v])/SCALE may overshoot but never
                # undershoots
                dmax = (D - min_a[v]) // scale
                w = wdense[u, v]
                for d in range(0, dmax + 1):
                    if d + 1 > maxd:
                        break
                    best = INF
                    bz = -1
                    for z in range(u + 1, v + 1):
                        l = G[(u * n + z - 1) * stride + d + 1]
                        r = G[(z * n + v) * stride + d + 1]
                        if l < INF and r < INF:
                            c = l + r
                            if c < best:
                                best = c
                                bz = z
                    if bz >= 0:
                        G[iv + d] = best + w
                        cz[iv + d] = bz
                    else:
                        G[iv + d] = INF
        out = (0 * n + x) * stride
        best = INF
        for d in range(maxd + 1):
            if G[out + d] < best:
                best = G[out + d]
        return best

    @njit(cache=True)
    def _wmin_kernel(n, x, scale, offs, levels, wdense, root_val, has_root,
                     costs_out, cz, cli, cri):
        """Bottom-up weighted-min DP over all intervals, two-candidate
        F+H transitions with running minima over a sorted merge.

        Interval id = u * n + v (u <= v).  levels/costs_out/cz/cli/cri
        share the offs layout.  Levels are integer scale-units; adding one
        root level means +scale.  Returns the root cost or +inf."""
        INF = 1e300
        for length in range(2, n + 1):
            for u in range(0, n - length + 1):
                v = u + length - 1
                iv = u * n + v
                b0 = offs[iv]
                m = offs[iv + 1] - b0
                for k in range(m):
                    costs_out[b0 + k] = INF
                w = wdense[u, v]
                for z in range(u + 1, v + 1):
                    il = u * n + (z - 1)
                    ir = z * n + v
                    bl = offs[il]
                    ml = offs[il + 1] - bl
                    br = offs[ir]
                    mr = offs[ir + 1] - br
                    i = 0
                    j = 0
                    minL = INF
                    minL_lvl = 0
                    minR = INF
                    minR_lvl = 0
                    while i < ml or j < mr:
                        if i < ml and (j >= mr or
                                       levels[bl + i] <= levels[br + j]):
                            s = levels[bl + i]
                            c_l = costs_out[bl + i]
                            i += 1
                            if j < mr and levels[br + j] == s:
                                c_r = costs_out[br + j]
                                j += 1
                            else:
                                c_r = INF
                        else:
                            s = levels[br + j]
                            c_l = INF
                            c_r = costs_out[br + j]
                            j += 1
                        if c_l < minL:
                            minL = c_l
                            minL_lvl = s
                        if c_r < minR:
                            minR = c_r
                            minR_lvl = s
                        lv = s + scale
                        lo = 0
                        hi = m
                        while lo < hi:
                            mid = (lo + hi) // 2
                            if levels[b0 + mid] < lv:
                                lo = mid + 1
                            else:
                                hi = mid
                        if lo >= m or levels[b0 + lo] != lv:
                            continue
                        val = INF
                        ch_z = -1
                        ch_l = -1
                        ch_r = -1
                        if c_l < INF and minR < INF:
                            val = c_l + minR
                            ch_z = z
                            ch_l = s
                            ch_r = minR_lvl
                        if c_r < INF and minL < INF:
                            v2 = minL + c_r
                            if v2 < val:
                                val = v2
                                ch_z = z
                                ch_l = minL_lvl
                                ch_r = s
                        if val >= INF:
                            continue
                        tot = val + w
                        if tot < costs_out[b0 + lo]:
                            costs_out[b0 + lo] = tot
                            cz[b0 + lo] = ch_z
                            cli[b0 + lo] = ch_l
                            cri[b0 + lo] = ch_r
        iv = x
        b0 = offs[iv]
        m = offs[iv + 1] - b0
        if has_root:
            lo = 0
            hi = m
            while lo < hi:
                mid = (lo + hi) // 2
                if levels[b0 + mid] < root_val:
                    lo = mid + 1
                else:
                    hi = mid
            if lo >= m or levels[b0 + lo] != root_val:
                return INF
            return costs_out[b0 + lo]
        best = INF
        for k in range(m):
            if costs_out[b0 + k] < best:
                best = costs_out[b0 + k]
        return best

def exact_weighted_min(arrivals, D, x, weights, critical=False):
    """Fraction-level minimum charged cost of a tree on [0, x].

    weights maps (x, (u, v)) -> Fraction (missing = 0). With critical=True
    only root level exactly D is allowed. Returns (cost, tree) where tree is
    the set of cells (u, v), or (None, None) if infeasible.

    Transitions use the two-candidate form F[ell-1] + H(ell-1) and
    H(ell-1) + F[ell-1] with prefix minima H over a single sorted merge
    of the child level lists -- no pairwise level product (paper Thm 4.3).
    """
    a = tuple(Fraction(v) for v in arrivals)
    D = Fraction(D)
    memo = {}

    def rec(u, v):
        """-> (levels, costs, choices); levels sorted unique, <= D."""
        if u == v:
            if a[u] <= D:
                return ([a[u]], [Fraction(0)], [None])
            return ([], [], [])
        hit = memo.get((u, v))
        if hit is not None:
            return hit
        w = weights.get((x, (u, v)), Fraction(0))
        best_cost = {}
        best_choice = {}
        for z in range(u + 1, v + 1):
            Ll, Cl, _ = rec(u, z - 1)
            Rl, Cr, _ = rec(z, v)
            if not Ll or not Rl:
                continue
            nl, nr = len(Ll), len(Rl)
            i = j = 0
            minL = minR = None          # (cost, level) over levels <= s
            while i < nl or j < nr:
                take_l = i < nl and (j >= nr or Ll[i] <= Rl[j])
                take_r = j < nr and (i >= nl or Rl[j] <= Ll[i])
                s = Ll[i] if take_l else Rl[j]
                c_l = Cl[i] if take_l else None
                c_r = Cr[j] if take_r else None
                if take_l:
                    i += 1
                if take_r:
                    j += 1
                if c_l is not None and (minL is None or c_l < minL[0]):
                    minL = (c_l, s)
                if c_r is not None and (minR is None or c_r < minR[0]):
                    minR = (c_r, s)
                lv = 1 + s
                if lv > D:
                    continue
                val = None
                choice = None
                if c_l is not None and minR is not None:
                    val = c_l + minR[0]
                    choice = (z, s, minR[1])       # left exact, right prefix
                if c_r is not None and minL is not None:
                    v2 = minL[0] + c_r
                    if val is None or v2 < val:
                        val = v2
                        choice = (z, minL[1], s)   # left prefix, right exact
                if val is None:
                    continue
                tot = w + val
                if lv not in best_cost or tot < best_cost[lv]:
                    best_cost[lv] = tot
                    best_choice[lv] = choice
        levels = sorted(best_cost)
        out = (levels, [best_cost[l] for l in levels],
               [best_choice[l] for l in levels])
        memo[(u, v)] = out
        return out

    levels, costs, _ = rec(0, x)
    if not levels:
        return None, None
    if critical:
        idx = {l: k for k, l in enumerate(levels)}
        if D not in idx:
            return None, None
        k = idx[D]
    else:
        k = min(range(len(costs)), key=costs.__getitem__)
    best = costs[k]

    tree = set()
    index = {}

    def pos(u, v, lv):
        key = (u, v)
        if key not in index:
            index[key] = {l: k for k, l in enumerate(memo[key][0])}
        return index[key][lv]

    def build(u, v, lv):
        if u == v:
            return
        _, _, choices = memo[(u, v)]
        z, lv_l, lv_r = choices[pos(u, v, lv)]
        tree.add((u, v))
        build(u, z - 1, lv_l)
        build(z, v, lv_r)

    build(0, x, levels[k])
    return best, tree


def exact_weighted_min_depth(arrivals, D, x, weights, pin=None):
    """Fraction-level pinned depth DP: the exact-arithmetic counterpart of
    ``fast_weighted_min_depth`` for the critical-pair exact formulation
    (plan Stage 2, sup:eq:exactlp pair form).

    State ([u,v], d) = minimum w_x-charge of a subtree on [u,v] rooted at
    absolute depth d.  Leaf u is free at depth d iff a_u + d <= D, unless
    pin = (leaf, depth) pins leaf ``leaf`` to absolute depth ``depth``
    (= D - a_leaf); then every feasible tree has root level exactly D and
    the answer is the single state ([0,x], 0).

    weights maps (x, (u, v)) -> Fraction (missing = 0).  Returns
    (cost, tree) with tree the set of cells, or (None, None) if infeasible.
    """
    a = tuple(Fraction(v) for v in arrivals)
    D = Fraction(D)
    n = len(a)
    min_a = [None] * n
    m = None
    for i in range(x + 1):
        m = a[i] if m is None or a[i] < m else m
        min_a[i] = m
    maxd = int(D - min_a[x])
    if maxd < 0:
        return None, None
    pin_leaf, pin_depth = (-1, -1) if pin is None else pin
    F = {}
    choice = {}
    for u in range(x + 1):
        for d in range(maxd + 1):
            if u == pin_leaf:
                ok = (d == pin_depth)
            else:
                ok = a[u] + d <= D
            if ok:
                F[(u, u, d)] = Fraction(0)
    for length in range(2, x + 2):
        for u in range(0, x - length + 2):
            v = u + length - 1
            w = weights.get((x, (u, v)), Fraction(0))
            for d in range(maxd + 1):
                if d + 1 > maxd:
                    break
                best = None
                bz = None
                for z in range(u + 1, v + 1):
                    l = F.get((u, z - 1, d + 1))
                    r = F.get((z, v, d + 1))
                    if l is None or r is None:
                        continue
                    c = l + r
                    if best is None or c < best:
                        best = c
                        bz = z
                if bz is not None:
                    F[(u, v, d)] = best + w
                    choice[(u, v, d)] = bz
    root_d = 0 if pin is not None else None
    if pin is None:
        best = None
        for d in range(maxd + 1):
            c = F.get((0, x, d))
            if c is not None and (best is None or c < best):
                best = c
                root_d = d
        if best is None:
            return None, None
    else:
        best = F.get((0, x, 0))
        if best is None:
            return None, None
    tree = set()

    def build(u, v, d):
        if u == v:
            return
        tree.add((u, v))
        z = choice[(u, v, d)]
        build(u, z - 1, d + 1)
        build(z, v, d + 1)

    build(0, x, root_d)
    return best, tree
