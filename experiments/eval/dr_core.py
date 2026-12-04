"""Core library for the (MinRep)/(MinS-Rep)/(DR) refutation search.

Theory source: `Промежуточные_точки_r0_r1_обновление(9).md`, sections
6.35-6.53.  All quantities follow the document exactly:

    e_min(b) = max({b_0} ∪ {b_v - v + 1 : 1 <= v < N})
    f(b)     = 2N - 2 + e_min(b)
    C        = f(b) - H
    Delta    = s_b^=(H) - C          (zone: Delta == 0)

    q-admissible tree for v:  D_T(b) == H  and  b_v + d_T(v) == H
    p_H(T)   = B_T + K_T,  B_T = 2N-2-d_T(0),  K_T = E_T - H >= 0
    q_{{v}}  = min p_H over admissible trees; minimizers attain it
    S_T      = sum_x (o_x(M_T) - H)_+          (SumEx, 6.37)
    gamma(T) = min |X| over augmentations M = M_T + X with
               last_tree(M) == T and D(M, b) == H
               (then M is tagged exact automatically: the preserved last
               tree keeps o_{N-1} = H with the tagged-critical leaf)

    (MinRep)    zone => forall v: exists minimizer with gamma <= K_T
    (MinS-Rep)  zone => among min-S_T minimizers exists gamma <= K_T
    (DR)        exists q_chi-minimizer with gamma <= K_T + (Delta-1)_+;
                singleton checks cover all chi (q_chi = min_v q_{{v}})

Everything is exact integer arithmetic; networks come from
fronts.cellmap.all_networks, so no search heuristic is involved.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from fronts.cellmap import all_networks

# ----------------------------------------------------------------- trees


def gen_trees(lo: int, hi: int):
    """All ordered full binary trees over leaves lo..hi.

    Representation: (split_k, left, right); leaf == None."""
    if lo == hi:
        return [None]
    out = []
    for k in range(lo + 1, hi + 1):
        for left in gen_trees(lo, k - 1):
            for right in gen_trees(k, hi):
                out.append((k, left, right))
    return out


def tree_cells(t, lo, hi):
    if t is None:
        return frozenset()
    k, left, right = t
    return tree_cells(left, lo, k - 1) | tree_cells(right, k, hi) \
        | frozenset({(lo, hi)})


def tree_depths(t, lo, hi, d=0, acc=None):
    """d_T(v) for every leaf v (number of internal nodes above it)."""
    if acc is None:
        acc = {}
    if t is None:
        acc[lo] = d
        return acc
    k, left, right = t
    tree_depths(left, lo, k - 1, d + 1, acc)
    tree_depths(right, k, hi, d + 1, acc)
    return acc


def tree_str(t, lo, hi):
    """Document-style nested string; every leaf printed as 0."""
    if t is None:
        return "0"
    k, left, right = t
    return f"({tree_str(left, lo, k - 1)},{tree_str(right, k, hi)})"


def cells_to_rows(cells, n):
    """rows[x] bitmask from cells (u=source, v=row); includes bit 0 and
    the diagonal, matching fronts.cellmap.model conventions."""
    rows = [(1 << x) | 1 for x in range(n)]
    for u, v in cells:
        rows[v] |= 1 << u
    return tuple(rows)


def cells_mask(cells, n):
    m = 0
    for u, v in cells:
        m |= 1 << (v * n + u)
    return m


def rows_mask(rows, n):
    """Mask of ALL cells of a network, same bit layout as cells_mask."""
    m = 0
    for x, r in enumerate(rows):
        for y in range(x + 1):
            if (r >> y) & 1:
                m |= 1 << (x * n + y)
    return m


# ---------------------------------------------------------- fast replay


def eval_int(rows, a):
    """(cost, outputs) with plain integer arrivals.

    Mirrors fronts.cellmap.model.evaluate_rows (validated in tests)."""
    n = len(a)
    levels = []
    for x, row in enumerate(rows):
        srcs = [y for y in range(x + 1) if (row >> y) & 1]
        cur = {x: a[x]}
        for k in range(len(srcs) - 2, -1, -1):
            y, ell = srcs[k], srcs[k + 1]
            cur[y] = 1 + max(cur[ell], levels[ell - 1][y])
        levels.append(cur)
    cost = sum(r.bit_count() - 1 for r in rows)
    return cost, tuple(levels[x][0] for x in range(n))


def last_tree_mask(cells, n):
    """Mask of the cells of the top combination of output n-1."""
    out = 0
    stack = [(0, n - 1)]
    while stack:
        u, x = stack.pop()
        if u == x:
            continue
        srcs = sorted(uu for uu, vv in cells if vv == x and uu >= u)
        assert srcs and srcs[0] == u and srcs[-1] == x, \
            f"row {x} chain broken over [{u},{x}]: {srcs}"
        for i in range(len(srcs) - 1):
            yi, z = srcs[i], srcs[i + 1]
            out |= 1 << (x * n + yi)
            stack.append((yi, z - 1))
    return out


# ------------------------------------------------------------ profiles


def e_min(b):
    return max([b[0]] + [b[v] - v + 1 for v in range(1, len(b))])


def arrival_snir_C(b, H):
    n = len(b)
    return 2 * n - 2 - H + e_min(b)


# --------------------------------------------------------- width cache


@dataclass
class WidthData:
    n: int
    trees: list = field(default_factory=list)          # (t, depths, rows, cmask, B)
    nets: list = field(default_factory=list)           # (cost, rows, cmask, ltm)


_CACHE: dict[int, WidthData] = {}


def width_data(n: int) -> WidthData:
    if n in _CACHE:
        return _CACHE[n]
    trees = []
    for t in gen_trees(0, n - 1):
        cells = tree_cells(t, 0, n - 1)
        rows = cells_to_rows(cells, n)
        depths = tuple(tree_depths(t, 0, n - 1)[v] for v in range(n))
        B = sum(r.bit_count() - 1 for r in rows)
        trees.append((t, depths, rows, rows_mask(rows, n), B,
                      cells_mask(cells, n)))
    nets = []
    for rows in all_networks(n):
        cost = sum(r.bit_count() - 1 for r in rows)
        cells = frozenset((y, x) for x, r in enumerate(rows)
                          for y in range(x + 1) if (r >> y) & 1)
        nets.append((cost, tuple(rows), rows_mask(rows, n),
                     last_tree_mask(cells, n)))
    wd = WidthData(n, trees, nets)
    _CACHE[n] = wd
    return wd


# ------------------------------------------------------- per-profile


@dataclass
class Minimizer:
    t: tuple
    tree: str
    depths: tuple
    rows: tuple
    B: int
    K: int
    S: int
    outputs: tuple
    gamma: int | None            # None == +infinity (no repair found)
    repairs: list                 # list of augmentations X (doc order (x,y))


@dataclass
class TaskResult:
    b: tuple
    H: int
    v: int
    C: int
    Delta: int | None
    q: int | None                # None == +infinity
    minimizers: list
    minrep_violation: bool = False
    minsrep_violation: bool = False
    dr_violation: bool = False


class ProfileOracle:
    """All exact quantities for one integer profile b at width n."""

    def __init__(self, b):
        self.b = tuple(int(x) for x in b)
        self.n = len(self.b)
        self.wd = width_data(self.n)
        self.bplus_cache: dict[tuple, tuple] = {}
        # delay of every network under b, computed lazily once
        self._net_delays: list[int] | None = None
        self._s_by_delay: dict[int, int] | None = None
        self._tree_out: list[tuple] | None = None

    # ---- networks under b ----
    def net_delays(self):
        if self._net_delays is None:
            self._net_delays = [max(eval_int(rows, self.b)[1])
                                for _, rows, _, _ in self.wd.nets]
        return self._net_delays

    def s_exact(self, H: int) -> int | None:
        """s_b^=(H): min cost of a valid network with global delay == H."""
        if self._s_by_delay is None:
            best: dict[int, int] = {}
            delays = self.net_delays()
            for (cost, _, _, _), d in zip(self.wd.nets, delays):
                if d not in best or cost < best[d]:
                    best[d] = cost
            self._s_by_delay = best
        return self._s_by_delay.get(H)

    def s_tagged(self, H: int, chi: tuple) -> int | None:
        """s_{b,chi}^=(H) via theorem 20 (TB): D(M,b) <= H, D(M,b+) == H+1."""
        bplus = tuple(self.b[v] + (1 if v in chi else 0)
                      for v in range(self.n))
        key = bplus
        if key not in self.bplus_cache:
            self.bplus_cache[key] = [max(eval_int(rows, bplus)[1])
                                     for _, rows, _, _ in self.wd.nets]
        dplus = self.bplus_cache[key]
        delays = self.net_delays()
        best = None
        for (cost, _, _, _), d, dp in zip(self.wd.nets, delays, dplus):
            if d <= H and dp == H + 1:
                if best is None or cost < best:
                    best = cost
        return best

    def Delta(self, H: int) -> int | None:
        s = self.s_exact(H)
        if s is None:
            return None
        return s - arrival_snir_C(self.b, H)

    # ---- trees under b ----
    def tree_outputs(self):
        if self._tree_out is None:
            self._tree_out = [eval_int(rows, self.b)[1]
                              for _, _, rows, _, _, _ in self.wd.trees]
        return self._tree_out

    def gamma_and_repairs(self, cmask_T: int, H: int,
                          proper_T: int | None = None,
                          limit: int | None = None):
        """Exact gamma(T): min extra cells over supersets of M_T with the
        same last tree and global delay H.  Returns (gamma, repairs).

        cmask_T: full-rows mask of the canonical base (subset test);
        proper_T: proper tree-cells mask (last-tree preservation test);
        limit: optional cap on the augmentation size (speed only)."""
        if proper_T is None:
            proper_T = cmask_T
        delays = self.net_delays()
        B_T = _bt_of(self.wd, cmask_T)
        best = None
        repairs: list = []
        for (cost, rows, cmask, ltm), d in zip(self.wd.nets, delays):
            if ltm != proper_T or (cmask & cmask_T) != cmask_T:
                continue
            if d != H:
                continue
            gamma = cost - B_T
            if limit is not None and gamma > limit:
                continue
            if best is None or gamma < best:
                best = gamma
                repairs = [_augmentation(cmask_T, cmask, self.n)]
            elif gamma == best:
                repairs.append(_augmentation(cmask_T, cmask, self.n))
        return best, repairs

    def minimizers(self, H: int, v: int):
        """All q_{{v}}-minimizers with full data, or ([], None)."""
        outs = self.tree_outputs()
        cand = []
        for (t, depths, rows, cmask, B, proper), o in zip(self.wd.trees, outs):
            if o[-1] != H:                      # D_T(b) == H
                continue
            if self.b[v] + depths[v] != H:      # tagged-critical leaf v
                continue
            E = max(o)
            K = E - H
            S = sum(max(x - H, 0) for x in o)
            cand.append((B + K, t, depths, rows, cmask, B, K, S, o, proper))
        if not cand:
            return [], None
        q = min(c[0] for c in cand)
        out = []
        for p, t, depths, rows, cmask, B, K, S, o, proper in cand:
            if p != q:
                continue
            g, repairs = self.gamma_and_repairs(cmask, H, proper)
            out.append(Minimizer(t, tree_str(t, 0, self.n - 1), depths,
                                 rows, B, K, S, o, g, repairs))
        return out, q

    def check(self, H: int, v: int, want_dr: bool = True) -> TaskResult:
        C = arrival_snir_C(self.b, H)
        Delta = self.Delta(H)
        mins, q = self.minimizers(H, v)
        res = TaskResult(self.b, H, v, C, Delta, q, mins)
        if not mins:
            return res
        slack = max(Delta - 1, 0) if Delta is not None else None
        if Delta == 0:
            if all(m.gamma is None or m.gamma > m.K for m in mins):
                res.minrep_violation = True
            smin = min(m.S for m in mins)
            if all(m.gamma is None or m.gamma > m.K
                   for m in mins if m.S == smin):
                res.minsrep_violation = True
        if want_dr and Delta is not None and slack is not None:
            if all(m.gamma is None or m.gamma > m.K + slack for m in mins):
                res.dr_violation = True
        return res


def _bt_of(wd: WidthData, cmask: int) -> int:
    for _, _, _, cm, B, _ in wd.trees:
        if cm == cmask:
            return B
    raise KeyError("mask is not a canonical base")


def _augmentation(cmask_T: int, cmask_M: int, n: int):
    """Cells of M \\ M_T in document order (row, source)."""
    diff = cmask_M & ~cmask_T
    out = []
    for x in range(n):
        for y in range(x + 1):
            if (diff >> (x * n + y)) & 1:
                out.append((x, y))
    return tuple(out)
