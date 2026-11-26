"""Complete finite CellMap fallback (paper Sec. IV).

Row-by-row DFS enumerating every valid network, with pruning:
  - cost bound: partial cost >= incumbent best is cut (the incumbent itself
    is a feasible solution, so no improving network is lost);
  - delay test: row x's output level exceeding D cuts the branch (levels
    only grow along a row: adding cells to later rows cannot lower L(x,0));
  - exact queries require max output level == D, budget queries <= D.
Pruning admissibility is stated and proved in the supplement (Sec. 14).
"""
from __future__ import annotations

import math
import signal
import threading
from fractions import Fraction

from fronts.cellmap.model import F, valid_row, evaluate_rows


class _SearchTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise _SearchTimeout()


def cellmap_optimize(arrivals, D, exact=True, upper=None,
                     support_cells=None, timeout_s=None):
    """Full exact search with incumbent pruning.

    upper=(cost, rows) is an optional sound witness (independently verified
    here).  support_cells: optional exact static support mask (frozenset of
    (u, v) cells, colleague corrigendum 2026-11-18); when given, cells
    outside the mask are forbidden in addition to the static dormant mask.
    timeout_s (if given, main thread only) is enforced with SIGALRM; on
    timeout a partial result is returned with complete=False,
    status="timeout", and the incumbent (cost, rows) found so far --
    cost=inf and rows=None mean no feasible network was seen yet, NOT
    infeasibility.  On normal return complete=True and status is "ok" or
    "infeasible" (full exhaustion proves there is no feasible network).
    Returns optimal cost, rows, and the number of DFS nodes visited.
    Intended for small N, for fallback, and for differential audits.
    """
    a_frac = tuple(F(x) for x in arrivals)
    D_frac = F(D)
    n = len(a_frac)
    # integer scaling of the hot path: replay levels are built from +delay
    # and max only, so scaling every quantity by `scale` (arrivals, D, and
    # the unit gate delay) yields identical comparisons with exact ints
    # instead of Fractions inside the DFS
    scale = 1
    for x in a_frac + (D_frac,):
        scale = scale * x.denominator // math.gcd(scale, x.denominator)
    a = tuple(int(x * scale) for x in a_frac)
    D = int(D_frac * scale)
    unit = scale                     # one gate delay, scaled
    # permanently dormant cells (sup:thm:outputkernel, note fallback sec.
    # 11): a cell J=(u,v) with G(u,v) + 2*eta(u) > D cannot appear in any
    # output tree of any feasible completion (G = min subtree level;
    # replay level l_J >= G + eta, so this is the sound static
    # sufficient form of the l_J + eta > D rule).  Valid only for
    # increasing-size / <=K search after smaller sizes are exhausted,
    # which is exactly this DFS.  Mandatory cells (0,v) are never
    # forbidden.
    G = [[None] * n for _ in range(n)]
    for u in range(n):
        G[u][u] = a[u]
    for length in range(2, n + 1):
        for u in range(0, n - length + 1):
            v = u + length - 1
            G[u][v] = min(unit + max(G[u][z - 1], G[z][v])
                          for z in range(u + 1, v + 1))
    forbidden = set()
    # colleague corrigendum 2026-11-18: the eta=2 dormant rule is refuted;
    # this production mask is the sound eta form (own output T_v always
    # has the mandatory cell (0,v) one level above any cell of row v;
    # the last row's topmost cell may be the tree root, hence eta=0).
    # Set PREFIXGEN_DISABLE_DORMANT=1 to audit with all dormant filters
    # off (mandatory check in the corrigendum).
    import os
    _dormant_on = os.environ.get("PREFIXGEN_DISABLE_DORMANT") != "1"
    if _dormant_on:
        for v in range(1, n):
            for u in range(1, v):      # u=0 cells are mandatory in their row
                # ancestors are needed only ABOVE row v (a root in the same
                # row v chains inside the row): eta = 0 for the last row,
                # else 1 (one covering cell up to a future root).  NOTE: the
                # colleague's eta=2 (sup:thm:outputkernel) is unsound as
                # stated -- counterexample a=(7/2,4,5/2,1,1/2), D=13/2,
                # cell (1,4): network rows (1,3,5,13,23) is feasible with
                # cell (1,4) at level 11/2 while G(1,4)+2 = 7 > D.
                eta = 0 if v == n - 1 else 1
                if G[u][v] + eta * unit > D:
                    forbidden.add((u, v))
    if support_cells is not None:
        for v in range(1, n):
            for u in range(1, v):
                if (u, v) not in support_cells:
                    forbidden.add((u, v))
    # state-dependent dormancy watch list: dynamic replay can only push
    # a cell over the bound near the static one (dynamic L >= G)
    watch = {}
    if _dormant_on:
        for v in range(1, n):
            for u in range(1, v):
                eta = 0 if v == n - 1 else 1
                if G[u][v] + (eta + 1) * unit > D and (u, v) not in forbidden:
                    watch.setdefault(v, []).append(u)
    allowed_cache = {0: 0}
    for x in range(1, n):
        m = 0
        for s in range(1, x):
            if (s, x) not in forbidden:
                m |= 1 << (s - 1)
        allowed_cache[x] = m
    best, witness = math.inf, None
    if upper is not None:
        candidate_cost, candidate_rows = upper
        cost, outputs, _ = evaluate_rows(list(candidate_rows), a_frac)
        if cost != candidate_cost:
            raise ValueError("upper cost does not match its CellMap")
        if max(outputs) > D_frac or (exact and max(outputs) != D_frac):
            raise ValueError("upper does not satisfy the delay condition")
        best, witness = cost, tuple(candidate_rows)

    # JIT path: same pruning rules compiled with numba (fallback/search.py
    # stays the reference implementation).  Disable with
    # PREFIXGEN_DISABLE_NUMBA=1; silently degrades to the Python dfs when
    # numba is not installed.
    if os.environ.get("PREFIXGEN_DISABLE_NUMBA") != "1":
        try:
            from . import _dfs_numba
            if _dfs_numba._HAVE_NUMBA:
                G_np = [[0] * n for _ in range(n)]
                for u in range(n):
                    for v in range(u, n):
                        G_np[u][v] = int(G[u][v])
                watch_mask = [0] * n
                for v, us in watch.items():
                    for u in us:
                        watch_mask[v] |= 1 << (u - 1)
                return _dfs_numba.run_dfs(
                    [int(x) for x in a], D, unit, G_np,
                    [allowed_cache[x] for x in range(n)], watch_mask, n,
                    exact, best if math.isfinite(best) else _dfs_numba.BIG,
                    witness if witness is not None else [0] * n, timeout_s)
        except ImportError:
            pass

    rows = [0] * n
    levels = [None] * n
    nodes = 0
    # run-2 instrumentation (spec stage 3): nodes cut by each admissible
    # pruning rule.  No new rules -- counters only.
    pruned = {"cost_bound": 0, "delay": 0, "validity": 0, "later_root": 0, "dormant": 0}

    def fill_levels(x, row):
        # levels[x] is a list over sources 0..x (None = inactive); lists
        # instead of dicts: this runs once per accepted DFS node
        lv = [None] * (x + 1)
        lv[x] = a[x]
        prev = x
        for y in range(x - 1, -1, -1):
            if not (row >> y) & 1:
                continue
            lv[y] = unit + max(lv[prev], levels[prev - 1][y])
            prev = y
        levels[x] = lv

    def dormant_inactive(x):
        """Activity-aware dormant rule (sup:thm:outputkernel, colleague
        clarification 2026-11-17): after row x is fixed, the actual
        output tree T_x is final.  Cells of row x NOT on T_x's
        last-source chain are inactive; if such a cell (u>0) has replay
        level ell with ell + 2 > D, no FUTURE output tree can contain
        it, so the cell is permanent dead weight and this branch is
        dominated by its kernel -- prune (valid only for the
        increasing-size search performed here)."""
        if x == 0:
            return False
        srcs = [y for y in range(x + 1) if (rows[x] >> y) & 1]
        chain = set()
        cur = 0
        while cur < x:
            nxt = min(y for y in srcs if y > cur)
            chain.add((cur, x))
            cur = nxt
        for y in srcs:
            if y and y != x and (y, x) not in chain:  # skip the diagonal bit
                lv = levels[x][y]
                if lv is not None and lv + 2 * unit > D:
                    return True
        return False

    def dyn_allowed(x, allowed):
        """State-dependent dormant filter for row x: recompute the
        replay level L(s,x) of each watched cell using the ACTUAL levels
        of the fixed rows below (levels[j][i] = level of cell (i,j)); a
        split whose left child cell is absent from a fixed row is
        impossible.  Forbid when L + 2 > D (eta(u)=2 for u>0)."""
        ws = watch.get(x)
        if not ws or x < 2:
            return allowed
        out = allowed
        for u in ws:
            if not (out >> (u - 1)) & 1:
                continue
            best_lv = None
            for z in range(u + 1, x + 1):
                # left child [u, z-1]: fixed row z-1 (absent cell => inf)
                if z - 1 == u - 1 or z - 1 == 0 and u == 0:
                    lv = 0
                elif z - 1 < u:
                    lv = None
                else:
                    row = z - 1
                    if (rows[row] >> u) & 1 and levels[row][u] is not None:
                        lv = levels[row][u]
                    else:
                        lv = None
                if lv is None:
                    continue
                rv = G[z][x]
                cur = unit + (lv if lv >= rv else rv)
                if best_lv is None or cur < best_lv:
                    best_lv = cur
            if best_lv is not None and best_lv + (0 if x == n - 1 else unit) > D:
                out &= ~(1 << (u - 1))
        return out

    def dfs(x, cost):
        nonlocal best, witness, nodes
        nodes += 1
        if cost >= best:
            pruned["cost_bound"] += 1
            return
        # later-root bound: every future row t > x contributes at least its
        # mandatory cell (0,t) (rows are disjoint by right end), so the
        # final cost is >= cost + (n-1-x) (sup:lem:rowremaining, root part)
        if cost + (n - 1 - x) >= best:
            pruned["later_root"] += 1
            return
        if x == n:
            if max(levels[t][0] for t in range(n)) == D:
                best, witness = cost, tuple(rows)
            return
        mandatory = 1 | (1 << x)
        allowed = dyn_allowed(x, allowed_cache[x])
        # ascending order matters: sparse rows first find cheap incumbents
        # early, and incumbent quality drives the cost-bound pruning
        for optional in range(1 << max(0, x - 1)):
            if optional & ~allowed:
                continue
            row = mandatory | (optional << 1)
            new_cost = cost + row.bit_count() - 1
            if new_cost >= best:
                pruned["cost_bound"] += 1
                continue
            if not valid_row(rows, x, row):
                pruned["validity"] += 1
                continue
            rows[x] = row
            fill_levels(x, row)
            if levels[x][0] > D:
                pruned["delay"] += 1
                continue
            if x == n - 1 and (max(levels[t][0] for t in range(n)) != D):
                pruned["delay"] += 1
                continue
            if x and dormant_inactive(x):
                pruned["dormant"] += 1
                continue
            dfs(x + 1, new_cost)

    def dfs_budget(x, cost):
        nonlocal best, witness, nodes
        nodes += 1
        if cost >= best:
            pruned["cost_bound"] += 1
            return
        if cost + (n - 1 - x) >= best:
            pruned["later_root"] += 1
            return
        if x == n:
            best, witness = cost, tuple(rows)
            return
        mandatory = 1 | (1 << x)
        allowed = allowed_cache[x]
        for optional in range(1 << max(0, x - 1)):
            if optional & ~allowed:
                continue
            row = mandatory | (optional << 1)
            new_cost = cost + row.bit_count() - 1
            if new_cost >= best:
                pruned["cost_bound"] += 1
                continue
            if not valid_row(rows, x, row):
                pruned["validity"] += 1
                continue
            rows[x] = row
            fill_levels(x, row)
            if levels[x][0] <= D:
                if x and dormant_inactive(x):
                    pruned["dormant"] += 1
                else:
                    dfs_budget(x + 1, new_cost)

    timed_out = False
    use_alarm = (timeout_s is not None
                 and threading.current_thread() is threading.main_thread())
    prev_handler = prev_timer = None
    if use_alarm:
        prev_handler = signal.getsignal(signal.SIGALRM)
        signal.signal(signal.SIGALRM, _alarm)
    try:
        if use_alarm:
            # setitimer(0) would DISABLE the timer; a nonpositive budget
            # means "no time left" -- fire immediately.  Arm INSIDE the
            # try: with a tiny budget the signal can arrive right after
            # setitimer and must land in the except below.
            prev_timer = signal.setitimer(signal.ITIMER_REAL,
                                          max(timeout_s, 1e-9))
        if exact:
            dfs(0, 0)
        else:
            dfs_budget(0, 0)
    except _SearchTimeout:
        timed_out = True
    finally:
        if use_alarm:
            signal.setitimer(signal.ITIMER_REAL,
                             *(prev_timer or (0.0, 0.0)))
            signal.signal(signal.SIGALRM, prev_handler)
    if timed_out:
        status = "timeout"
    elif witness is not None:
        status = "ok"
    else:
        status = "infeasible"
    return {"cost": best, "rows": witness, "nodes": nodes,
            # run-2 point-pipeline instrumentation (spec stage 3)
            "visited_nodes": nodes,
            "complete": not timed_out,
            "status": status,
            "current_size": None if math.isinf(best) else best,
            "pruned_nodes_by_rule": dict(pruned),
            "open_frontier_size": nodes if timed_out else 0,
            "replayed_maps": 0}  # this search replays no stored maps
