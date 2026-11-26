"""Directed exact fallback: DFS over output trees with r_x(S) bound pruning.

Alternative backend to ``search.cellmap_optimize`` (row-by-row bitmask DFS).
The search space is the Cartesian product of per-output prefix trees (the
columns of the charge LP), enumerated lazily through a level-DP with
backpointers, instead of row bitmasks:

  - outputs are processed in decreasing x; in exact mode an outer loop
    fixes the critical output y (root level exactly D; y candidates whose
    level-D tree set is empty are combinatorially excluded up front);
  - size bound: a partial union S with |S| >= U (the incumbent cost) is
    cut -- the replayed cost is never below |S|;
  - r-bound: |S| + max over remaining outputs of r_x(S) >= U cuts, where
    r_x(S) = min number of tree cells of output x outside S, computed by
    the exact weighted interval DP with 0/1 weights (cached, LRU);
  - sizes ascend implicitly through a best-found bound: the search keeps
    the smallest replay-valid network (a leaf's |S| always equals its
    replayed cost, so the first improving witness tightens the bound for
    the rest of the enumeration); complete exhaustion of the window
    [c_lo, U) proves the incumbent optimal (or infeasibility when U is
    absent), exactly as in the row DFS;
  - mode="near_defect" additionally takes a verified charge-LP dual
    {"weights", "z", "delta"} and restricts the search to networks with
    |S| <= B + delta (B = sum z): trees with defect e_x(T) = charge(T) -
    z_x > delta are skipped at generation, a partial defect E = sum e_x
    cuts at E > delta, and a leaf must satisfy E + Q + R <= delta with
    Q = sum_{I in S} (1 - c_I), R = sum_{I in S} sum_{y: I not in T_y}
    w_{y,I}, c_I = sum_y w_{y,I} (near-defect lemma; the identity
    |S| = B + E + Q + R holds exactly, so with z_x = min-charge the
    internal cuts are sound and monotone in E).

Timeouts use only SIGALRM (a self-scheduled ITIMER_REAL with handler and
timer save/restore), no subprocesses or threads.  On timeout the partial
counters are returned with complete=False and status="timeout".
"""
from __future__ import annotations

import math
import signal
from collections import OrderedDict
from fractions import Fraction

from fronts.cellmap.model import F, tree_to_rows, evaluate_rows
from fronts.charge_lp.separation import exact_weighted_min

_R_CACHE_MAX = 4096

# cap on the total number of enumerated trees materialized in the
# interval memo: past this the search space is treated as "ran out of
# budget" (the point keeps its certified bracket), NOT as a proof.  A
# memo entry is (level, frozenset-of-cells); without the cap the
# enumeration on real-arrival profiles allocates gigabytes faster than
# any timeout can interrupt.
_GEN_TOTAL_CAP = 2_000_000


class _TreeTimeout(Exception):
    pass


class _SearchSpaceTooLarge(Exception):
    """The tree enumeration exceeded its memory budget; handled exactly
    like a timeout (no answer is claimed)."""


def _alarm(signum, frame):
    raise _TreeTimeout()


def _norm_weights(weights):
    """Accept dual weights keyed either (x, (u, v)) -> Fraction or in the
    certificate's string form "x|u,v" -> str(Fraction)."""
    out = {}
    for key, value in weights.items():
        if isinstance(key, str):
            x, uv = key.split("|")
            u, v = uv.split(",")
            out[(int(x), (int(u), int(v)))] = F(value)
        else:
            out[(key[0], tuple(key[1]))] = F(value)
    return out


def _is_snap_exact(arrivals, D):
    """True if every arrival and D land exactly on the LevelSets integer
    micro-grid (denominator dividing 10^6 after scaling)."""
    scale = 10 ** 6
    for v in list(arrivals) + [D]:
        if (F(v) * scale).denominator != 1:
            return False
    return True


def _leaf_depth(tree, leaf):
    """Depth of ``leaf`` inside a prefix tree (cells on its root path;
    the root cell contributes one level)."""
    return sum(1 for (u, v) in tree if u <= leaf <= v)


class _FastR:
    """Numba-backed exact-integer computation of the 0/1-weighted r values.

    One run of the separation kernel per S yields r_x'(S) = min |T\\S| for
    every output x' at once (the 0/1 weight pattern is shared across
    outputs), plus the argmin trees and the critical (root level == D)
    variants.  Costs are small non-negative integers summed in float64 --
    exact; admitted levels may exceed D by the snap epsilon, which can only
    UNDerestimate an r value (weaker pruning, never unsound).  Used only
    for snap-exact (dyadic) profiles; otherwise the Fraction DP path.
    """

    def __init__(self, arrivals, D):
        from fronts.charge_lp.separation import (
            HAVE_NUMBA, LevelSets, SCALE, _wmin_kernel)
        if not HAVE_NUMBA:
            raise ImportError("numba not available")
        import numpy as np
        self.n = len(arrivals)
        self.D = F(D)
        self.SCALE = SCALE
        self._kernel = _wmin_kernel
        self.ls = LevelSets(arrivals, D)
        n = self.n
        lev = self.ls.lev
        offs = np.zeros(n * n + 1, dtype=np.int64)
        total = sum(len(lev[u][v]) for u in range(n) for v in range(u, n))
        levels = np.empty(total, dtype=np.int64)
        pos = 0
        for iv in range(n * n):
            offs[iv] = pos
            u, v = divmod(iv, n)
            if v < u:
                continue
            lst = lev[u][v]
            if lst:
                levels[pos:pos + len(lst)] = lst
                pos += len(lst)
        offs[n * n] = pos
        self.offs, self.levels = offs, levels
        self.costs = np.full(total, 1e300)
        # leaves keep cost 0 across kernel runs (the kernel only rewrites
        # length >= 2 intervals, exactly like fast_weighted_min_nb)
        for u in range(n):
            if lev[u][u]:
                self.costs[offs[u * n + u]] = 0.0
        self.cz = np.full(total, -1, dtype=np.int64)
        self.cli = np.full(total, -1, dtype=np.int64)
        self.cri = np.full(total, -1, dtype=np.int64)
        self.wdense = np.ones((n, n))
        self.d_snap = int(round(float(self.D) * SCALE))
        self.inf = 1e300

    def compute(self, S):
        """-> (feasible, r, trees, crit_r, crit_trees): per-output r_x'(S)
        (None-filled where infeasible), argmin trees, and the critical
        variants restricted to root level == D."""
        n = self.n
        wd = self.wdense
        wd[:] = 1.0
        for (u, v) in S:
            wd[u, v] = 0.0
        self._kernel(n, 0, self.SCALE, self.offs, self.levels, wd,
                     0.0, False, self.costs, self.cz, self.cli, self.cri)
        lev = self.ls.lev
        r = [None] * n
        trees = [None] * n
        crit_r = [None] * n
        crit_trees = [None] * n
        for xp in range(1, n):
            b0 = self.offs[xp]
            m = self.offs[xp + 1] - b0
            if m == 0:
                return False, r, trees, crit_r, crit_trees
            seg = self.costs[b0:b0 + m]
            k = int(seg.argmin())
            c = float(seg[k])
            if c >= self.inf:
                return False, r, trees, crit_r, crit_trees
            r[xp] = c
            trees[xp] = self._decode(xp, lev[0][xp][k])
            kd = self.ls.lidx[0][xp].get(self.d_snap)
            if kd is not None and float(self.costs[b0 + kd]) < self.inf:
                crit_r[xp] = float(self.costs[b0 + kd])
                crit_trees[xp] = self._decode(xp, self.d_snap)
        return True, r, trees, crit_r, crit_trees

    def _decode(self, xp, root_val):
        cells = set()
        offs = self.offs
        ls = self.ls
        n = self.n

        def build(u, v, lvl_val):
            if u == v:
                return
            k = ls.lidx[u][v][lvl_val]
            base = offs[u * n + v] + k
            z = int(self.cz[base])
            cells.add((u, v))
            build(u, z - 1, int(self.cli[base]))
            build(z, v, int(self.cri[base]))

        build(0, xp, root_val)
        return frozenset(cells)


class _TreeEnum:
    """Lazy enumeration of all prefix trees on [0, x] with root level
    <= D (== D when critical, i.e. x is the critical output of an exact
    query).

    Subtrees are context-free: the (level, tree) list of each interval is
    memoized once per (arrivals, D) and full trees are streamed through
    the split recursion -- nothing is re-enumerated at search nodes.
    """

    def __init__(self, arrivals, D):
        self.a = tuple(F(v) for v in arrivals)
        self.D = F(D)
        self.n = len(self.a)
        self._memo: dict[tuple[int, int], list] = {}
        self._gen_total = 0

    def trees(self, x, critical=False, pin=None):
        """Yield trees (frozensets of (u, v) cells) on [0, x].

        pin=(leaf, depth) further restricts to trees whose ``leaf`` sits
        at exactly that depth (critical-pair exact formulation, plan
        Stage 2; sup:thm:exactneardefect)."""
        if x == 0:
            if self.a[0] <= self.D and (not critical or self.a[0] == self.D):
                if pin is None or (pin[0] == 0 and pin[1] == 0):
                    yield frozenset()
            return
        for lv, t in self._gen(0, x):
            if critical and lv != self.D:
                continue
            if pin is not None and _leaf_depth(t, pin[0]) != pin[1]:
                continue
            yield t

    def _gen(self, u, v):
        if u == v:
            if self.a[u] <= self.D:
                yield self.a[u], frozenset()
            return
        key = (u, v)
        hit = self._memo.get(key)
        if hit is None:
            hit = {}
            for z in range(u + 1, v + 1):
                for ll, tl in self._gen(u, z - 1):
                    for rl, tr in self._gen(z, v):
                        lv = ll + 1 if ll >= rl else rl + 1
                        if lv <= self.D:
                            cells = tl | tr | {(u, v)}
                            if cells not in hit:
                                if self._gen_total >= _GEN_TOTAL_CAP:
                                    raise _SearchSpaceTooLarge(
                                        f"tree memo cap at interval {(u, v)}")
                                self._gen_total += 1
                                hit[cells] = lv
            self._memo[key] = hit
        yield from ((lv, t) for t, lv in hit.items())


class _Searcher:
    def __init__(self, a, D, exact, U, c_lo, dual):
        self.a = a
        self.n = len(a)
        self.D = F(D)
        self.exact = exact
        self.U = U
        self.c_lo = c_lo
        self.enum = _TreeEnum(a, D)
        self.critical_y = None
        self.solution = None  # (cost, rows) of the best witness found
        self.best = Fraction(U) if U is not None else math.inf
        self.depth = 0
        self.max_depth = 0
        self.stats = {
            "nodes": 0,
            "visited_nodes": 0,
            "replayed_maps": 0,
            "pruned_nodes_by_rule": {"size": 0, "r_bound": 0, "defect": 0,
                                     "delay": 0, "validity": 0},
            "per_output": {"visited_at": [0] * self.n,
                           "trees_at": [0] * self.n},
            "current_size": None,
            "critical_feasible": None,
        }
        self._all_cells = [(u, v) for v in range(self.n)
                           for u in range(v)]
        # per-S bound cache: S-tuple -> _compute_s result, shared across
        # sizes and critical outputs (the bounds depend on S only)
        self._s_cache = OrderedDict()
        self._fast = None
        if _is_snap_exact(a, self.D):
            try:
                self._fast = _FastR(a, self.D)
            except ImportError:
                self._fast = None
        self.near = dual is not None
        self.pin = None           # (leaf, depth) for the designated pair
        if self.near:
            self.weights = _norm_weights(dual["weights"])
            self.z = [F(v) for v in dual["z"]]
            self.delta = F(dual["delta"])
            self._nd_cache = {}
            charge = {}
            for (x, cell), w in self.weights.items():
                charge[cell] = charge.get(cell, Fraction(0)) + w
            self.cell_charge = charge

    def set_pair_dual(self, weights, z, delta, pin):
        """Switch to a critical-pair dual (plan Stage 2 exact near-defect,
        sup:thm:exactneardefect): the designated output's family is pinned
        to trees with ``leaf`` at absolute ``pin`` depth, the defect budget
        is delta = K - q_pair (ANY nonnegative value; the defect identity
        and filters are delta-agnostic).  Invalidates the near-defect tree
        cache (it depends on weights/delta/pin)."""
        self.near = True
        self.weights = _norm_weights(weights)
        self.z = [F(v) for v in z]
        self.delta = F(delta)
        self.pin = pin
        self._nd_cache = {}
        charge = {}
        for (x, cell), w in self.weights.items():
            charge[cell] = charge.get(cell, Fraction(0)) + w
        self.cell_charge = charge

    # -- LP-guided bound ------------------------------------------------
    def _compute_s(self, S):
        """Bounds for one cell set S: (feasible, r, trees, crit_r,
        crit_trees) per output; feasible=False if some output has no
        level-feasible tree on top of S at all."""
        n = self.n
        if self._fast is not None:
            return self._fast.compute(S)
        one = Fraction(1)
        r = [None] * n
        trees = [None] * n
        for xp in range(1, n):
            weights = {(xp, c): one for c in self._all_cells if c not in S}
            cost, tree = exact_weighted_min(self.a, self.D, xp, weights)
            if cost is None:
                return False, r, trees, [None] * n, [None] * n
            r[xp] = cost
            trees[xp] = tree
        return True, r, trees, [None] * n, [None] * n

    def _bounds(self, x, S):
        """Cached per-node bounds: (max_r, preferred, crit) where

        max_r   -- max over remaining outputs {0..x} of r_x'(S), or None
                   if some remaining output has no level-feasible tree;
        preferred -- {x': a min-|T\\S| tree of output x'} (r-optimal
                   children, used for find-fast ordering);
        crit    -- exact mode only, while the critical output y <= x is
                   still unprocessed: (r^=_y(S), tree) with root level
                   == D forced, or (None, None) if no critical tree can
                   be built on top of S at all (None when unavailable).
        """
        skey = tuple(sorted(S))
        entry = self._s_cache.get(skey)
        if entry is None:
            entry = self._compute_s(S)
            self._s_cache[skey] = entry
            if len(self._s_cache) > _R_CACHE_MAX:
                self._s_cache.popitem(last=False)
        feasible, r, trees, crit_r, crit_trees = entry
        if not feasible:
            return None, {}, None
        worst = max(r[1:x + 1])
        pref = {xp: trees[xp] for xp in range(1, x + 1)}
        crit = None
        if self.exact and self.critical_y is not None \
                and self.critical_y <= x and crit_r[self.critical_y] \
                is not None:
            crit = (crit_r[self.critical_y],
                    crit_trees[self.critical_y])
        return worst, pref, crit

    def _ex(self, x, t):
        charge = sum((self.weights.get((x, cell), Fraction(0))
                      for cell in t), Fraction(0))
        return charge - self.z[x]

    def _q_plus_r(self, S, chosen):
        q = Fraction(0)
        for cell in S:
            q += 1 - self.cell_charge.get(cell, Fraction(0))
        r = Fraction(0)
        for x, t in chosen.items():
            for cell in S - t:
                r += self.weights.get((x, cell), Fraction(0))
        return q + r

    # -- DFS -------------------------------------------------------------
    def _leaf(self, S, size, defect, chosen):
        st = self.stats
        if self.near and defect + self._q_plus_r(S, chosen) > self.delta:
            st["pruned_nodes_by_rule"]["defect"] += 1
            return False
        trees_list = [chosen.get(x, frozenset()) for x in range(self.n)]
        rows = tree_to_rows(self.n, trees_list)
        try:
            cost, outputs, _ = evaluate_rows(rows, self.a)
        except ValueError:
            st["pruned_nodes_by_rule"]["validity"] += 1
            return False
        st["replayed_maps"] += 1
        if cost != size:
            # union not companion-closed; the network's own solution-tree
            # assignment is enumerated at the replay-cost size
            st["pruned_nodes_by_rule"]["validity"] += 1
            return False
        top = max(outputs)
        if top > self.D or (self.exact and top != self.D):
            st["pruned_nodes_by_rule"]["delay"] += 1
            return False
        if cost < self.best:
            self.best = cost
            self.solution = (cost, rows)
            st["current_size"] = cost
        # stop everything only when the LP floor c_lo is attained
        return self.best <= self.c_lo

    def _dfs(self, x, S, size, defect, chosen):
        st = self.stats
        st["nodes"] += 1
        st["visited_nodes"] += 1
        st["per_output"]["visited_at"][x] += 1
        self.depth += 1
        if self.depth > self.max_depth:
            self.max_depth = self.depth
        try:
            pruned = st["pruned_nodes_by_rule"]
            if size >= self.best:
                pruned["size"] += 1
                return False
            if self.near and defect > self.delta:
                pruned["defect"] += 1
                return False
            if x == 0:
                # no remaining outputs: no r-bound to compute
                return self._leaf(S, size, defect, chosen)
            bound, pref, crit = self._bounds(x, S)
            if bound is None:
                pruned["r_bound"] += 1
                return False
            if size + bound >= self.best:
                pruned["r_bound"] += 1
                return False
            if crit is not None:
                if crit[0] is None:
                    # the critical output cannot be completed on top of S
                    pruned["r_bound"] += 1
                    return False
                if size + crit[0] >= self.best:
                    pruned["r_bound"] += 1
                    return False
            critical = self.exact and x == self.critical_y
            preferred = None
            if critical and crit is not None:
                preferred = crit[1]
            else:
                preferred = pref.get(x)
            for e, t in self._children(x, critical, preferred):
                st["per_output"]["trees_at"][x] += 1
                new_size = size + len(t - S)
                if new_size >= self.best:
                    pruned["size"] += 1
                    continue
                if self.near and defect + e > self.delta:
                    pruned["defect"] += 1
                    continue
                if self._dfs(x - 1, S | t, new_size,
                             defect + e, {**chosen, x: t}):
                    return True
            return False
        finally:
            self.depth -= 1

    def _nd_list(self, x, critical):
        """Near-defect candidates of output x: (e_x, tree) pairs with
        e_x <= delta, sorted by defect ascending (S-independent, so the
        list is built once and shared across nodes).  Trees filtered out
        at generation are counted once under the defect rule."""
        key = (x, critical, self.pin)
        hit = self._nd_cache.get(key)
        if hit is not None:
            return hit
        out = []
        skipped = 0
        for t in self.enum.trees(x, critical=critical,
                                 pin=self.pin if critical else None):
            e = self._ex(x, t)
            if e > self.delta:
                skipped += 1
            else:
                out.append((e, t))
        out.sort(key=lambda et: et[0])
        self.stats["pruned_nodes_by_rule"]["defect"] += skipped
        self._nd_cache[key] = out
        return out

    def _children(self, x, critical, preferred):
        """r-optimal child first (fast witness location), then the lazy
        enumeration, skipping the duplicate of the preferred tree.
        Yields (e_x, tree) pairs (e_x = 0 in plain mode)."""
        if self.near:
            if preferred is not None:
                yield self._ex(x, preferred), preferred
            for e, t in self._nd_list(x, critical):
                if t != preferred:
                    yield e, t
            return
        zero = Fraction(0)
        if preferred is not None:
            yield zero, preferred
        for t in self.enum.trees(x, critical=critical,
                                 pin=self.pin if critical else None):
            if t != preferred:
                yield zero, t

    def _run_critical(self, y):
        """Exhaust the search with output y designated (exact mode)."""
        self.critical_y = y
        return self._dfs(self.n - 1, frozenset(), 0, Fraction(0), {})

    def run(self):
        """Exhaustive per-y exploration under a best-found size bound: the
        smallest replay-valid network found is the optimum (sizes ascend
        implicitly through the bound; the size counter |S| of a leaf
        always equals its replayed cost)."""
        if self.best <= self.c_lo:
            return True  # sound witness already at c_lo: cannot improve
        if self.exact:
            ys = [y for y in range(self.n)
                  if next(self.enum.trees(y, critical=True), None)
                  is not None]
            self.stats["critical_feasible"] = ys
            for y in ys:
                self.critical_y = y
                if self._dfs(self.n - 1, frozenset(), 0, Fraction(0), {}):
                    break
        else:
            self.critical_y = None
            self._dfs(self.n - 1, frozenset(), 0, Fraction(0), {})
        return self.solution is not None


def tree_fallback(arrivals, D, exact=True, upper=None, c_lo=None,
                  timeout_s=None, mode="plain", dual=None):
    """Directed tree-enumeration fallback; same result contract as
    ``cellmap_optimize`` (cost/rows/nodes/complete) plus the run-2
    instrumentation fields (visited_nodes, current_size,
    pruned_nodes_by_rule, open_frontier_size, replayed_maps,
    exhausted_sizes) and per-output stats.

    upper=(cost, rows) is an optional sound witness (independently
    verified, as in cellmap_optimize).  c_lo is the first network size
    to enumerate (lower sizes are certified empty by the LP ceil bound).
    mode="near_defect" requires dual={"weights", "z", "delta"} from a
    verified charge-LP certificate and restricts the search to |S| <=
    sum(z) + delta.  mode="near_defect_exact" requires
    dual={"pairs": [dict(y=, v=, dv=, weights=, z=, q=), ...]} from the
    critical-PAIR LP stage (plan Stage 2, sup:thm:exactneardefect) and
    runs the fixed-K loop: K ascends from ceil(min q_pair); every pair
    with q_pair <= K is searched with delta = K - q_pair and the
    designated output pinned to leaf v at depth dv; a new witness ends
    the search (optimal: all smaller K exhausted), full exhaustion at K
    proves s_= (D) > K and raises K.  timeout_s (if given) is enforced
    with SIGALRM only; on timeout a partial result with
    status="timeout" is returned.
    """
    a = tuple(F(v) for v in arrivals)
    n, D = len(a), F(D)
    if mode not in ("plain", "near_defect", "near_defect_exact"):
        raise ValueError(f"unknown mode {mode!r}")
    if mode == "near_defect" and dual is None:
        raise ValueError("near_defect mode requires a charge-LP dual")
    if mode == "near_defect_exact":
        if not exact:
            raise ValueError("near_defect_exact requires exact=True")
        if dual is None or not dual.get("pairs"):
            raise ValueError("near_defect_exact requires dual['pairs']")
    best, witness = math.inf, None
    if upper is not None:
        candidate_cost, candidate_rows = upper
        cost, outputs, _ = evaluate_rows(list(candidate_rows), a)
        if cost != candidate_cost:
            raise ValueError("upper cost does not match its CellMap")
        if max(outputs) > D or (exact and max(outputs) != D):
            raise ValueError("upper does not satisfy the delay condition")
        best, witness = cost, list(candidate_rows)
    U = None if witness is None else best
    if c_lo is None:
        c_lo = n - 1
    searcher = _Searcher(a, D, exact, U, c_lo,
                         dual if mode == "near_defect" else None)

    timed_out = False
    prev_handler = prev_timer = None
    if timeout_s is not None:
        prev_handler = signal.getsignal(signal.SIGALRM)
        signal.signal(signal.SIGALRM, _alarm)
    try:
        if timeout_s is not None:
            # setitimer(0) would DISABLE the timer; nonpositive means "no
            # time left" -- fire immediately.  Arm INSIDE the try: with a
            # tiny budget the signal can arrive right after setitimer and
            # must land in the except below.
            prev_timer = signal.setitimer(signal.ITIMER_REAL,
                                          max(timeout_s, 1e-9))
        if mode == "near_defect_exact":
            _run_exact_pairs(searcher, dual["pairs"], U)
        else:
            searcher.run()
    except _TreeTimeout:
        timed_out = True
    except _SearchSpaceTooLarge:
        # memory-budget bail: identical semantics to a timeout --
        # the point keeps its certified bracket, nothing is claimed
        timed_out = True
    finally:
        if timeout_s is not None:
            signal.setitimer(signal.ITIMER_REAL,
                             *(prev_timer or (0.0, 0.0)))
            signal.signal(signal.SIGALRM, prev_handler)

    st = searcher.stats
    top = U if U is not None else n * (n - 1) // 2 + 1
    if searcher.solution is not None:
        best, witness = searcher.solution
    if not timed_out:
        st["exhausted_sizes"] = list(
            range(c_lo, best if math.isfinite(best) else top))
    out = {
        "cost": best, "rows": witness, "nodes": st["nodes"],
        "visited_nodes": st["visited_nodes"],
        "complete": not timed_out,
        "current_size": st["current_size"],
        "pruned_nodes_by_rule": dict(st["pruned_nodes_by_rule"]),
        "open_frontier_size": searcher.max_depth if timed_out else 0,
        "replayed_maps": st["replayed_maps"],
        "exhausted_sizes": st.get("exhausted_sizes"),
        "per_output": st["per_output"],
        "critical_feasible": st["critical_feasible"],
        "status": "timeout" if timed_out else "ok",
    }
    if not timed_out and witness is None:
        out["status"] = "infeasible"
    return out


def _run_exact_pairs(searcher, pairs, U):
    """Fixed-K loop over admissible critical pairs (sup:thm:exactneardefect).

    K ascends from ceil(min q_pair).  At each K, every pair with
    q_pair <= K is searched with delta = K - q_pair and the designated
    output pinned to (v, dv); pairs with q_pair > K cannot witness a
    network of size <= K and are skipped.  A NEW witness (cost strictly
    below the running best) is globally optimal: all sizes below the
    current K were exhausted in previous rounds.  Full exhaustion at K
    proves s_= (D) > K.  The loop ends at an incumbent (K == U proves
    the incumbent optimal) or when K passes the maximum possible number
    of cells.
    """
    import math as _math
    qs = [(F(p["q"]), p) for p in pairs]
    qs.sort(key=lambda t: t[0])
    K = int(_math.ceil(float(qs[0][0]))) if qs else searcher.n - 1
    max_cells = searcher.n * (searcher.n - 1) // 2
    limit = U if U is not None else max_cells
    while K <= limit:
        ran = False
        for q, p in qs:
            if q > K:
                continue
            ran = True
            before = searcher.best
            searcher.set_pair_dual(p["weights"], p["z"], F(K) - q,
                                   (p["v"], p["dv"]))
            searcher._run_critical(p["y"])
            if searcher.solution is not None and searcher.best < before:
                return          # new witness: globally optimal
        if not ran or K >= limit:
            break               # no pair can reach K (should not happen)
        K += 1
