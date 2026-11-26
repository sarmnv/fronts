"""Numba JIT kernel for the complete CellMap DFS (exact and budget).

Mirrors ``fallback/search.py`` rule for rule; the pure-Python dfs remains
the reference and the fallback when numba is unavailable
(``PREFIXGEN_DISABLE_NUMBA=1``).  Differential tests compare both on every
change.

Design notes:
- All state lives in numpy arrays so the kernel runs ``nogil``: a
  ``threading.Timer`` sets ``stop_flag`` on timeout (SIGALRM cannot fire
  while the GIL is held inside the kernel).
- ``levels`` is an (n, n) int64 matrix, -1 = inactive (the Python dict's
  None); ``G`` the scaled static level table; ``watch_mask[x]`` holds the
  watched source bits of row x in ``allowed`` coordinates (bit u-1).
- cost arithmetic: ``new_cost = cost + popcount(row) - 1`` (row size),
  mirroring the Python dfs exactly -- for x == 0 the diagonal and the
  bit-0 cell coincide, so the mandatory part contributes a single bit.
"""
from __future__ import annotations

import math
import threading

import numpy as np

try:
    from numba import njit
    _HAVE_NUMBA = True
except ImportError:                       # pragma: no cover - env guard
    njit = None
    _HAVE_NUMBA = False

BIG = 1 << 60


if _HAVE_NUMBA:

    @njit(nogil=True)
    def _popcount(v):
        c = 0
        while v:
            v &= v - 1
            c += 1
        return c

    @njit(nogil=True)
    def _valid_row(rows, x, row):
        # exact mirror of cellmap.model.valid_row (companion-cell check)
        if not (row & 1) or not (row & (1 << x)):
            return False
        for y in range(x - 1, 0, -1):
            if not (row >> y) & 1:
                continue
            z = x
            for t in range(y + 1, x + 1):
                if (row >> t) & 1:
                    z = t
                    break
            if z - 1 > y and not (rows[z - 1] >> y) & 1:
                return False
        return True

    @njit(nogil=True)
    def _fill_levels(x, row, a, unit, levels):
        # levels[x, y] = replay level of cell (y, x); -1 = inactive.
        # walks the sources of row x from the diagonal down, exactly like
        # the Python fill_levels
        for y in range(x):
            levels[x, y] = -1
        levels[x, x] = a[x]
        prev = x
        prev_lv = a[x]
        for y in range(x - 1, -1, -1):
            if not (row >> y) & 1:
                continue
            other = levels[prev - 1, y]
            cur = unit + (prev_lv if prev_lv >= other else other)
            levels[x, y] = cur
            prev_lv = cur
            prev = y

    @njit(nogil=True)
    def _dormant_inactive(x, rows, levels, D, unit):
        # activity-aware dormant rule; chain bits mirror the Python set of
        # (cur, x) chain cells
        src_mask = rows[x]
        chain = 0
        cur = 0
        while cur < x:
            nxt = x
            for t in range(cur + 1, x + 1):
                if (src_mask >> t) & 1:
                    nxt = t
                    break
            chain |= 1 << cur
            cur = nxt
        for y in range(1, x):
            if not (src_mask >> y) & 1 or y == x:
                continue
            if (chain >> y) & 1:
                continue
            lv = levels[x, y]
            if lv != -1 and lv + 2 * unit > D:
                return True
        return False

    @njit(nogil=True)
    def _dyn_allowed(x, allowed, rows, levels, G, watch_mask, D, unit, n):
        ws = watch_mask[x]
        if ws == 0 or x < 2:
            return allowed
        out = allowed
        m = ws
        while m:
            low = m & (-m)
            m ^= low
            u = 1
            t = low
            while t > 1:
                t >>= 1
                u += 1
            if not (out >> (u - 1)) & 1:
                continue
            best_lv = -1
            for z in range(u + 1, x + 1):
                zrow = z - 1
                if zrow == u - 1 or (zrow == 0 and u == 0):
                    lv = 0
                elif zrow < u:
                    lv = -1
                elif (rows[zrow] >> u) & 1 and levels[zrow, u] != -1:
                    lv = levels[zrow, u]
                else:
                    lv = -1
                if lv == -1:
                    continue
                rv = G[z, x]
                cur = unit + (lv if lv >= rv else rv)
                if best_lv == -1 or cur < best_lv:
                    best_lv = cur
            if best_lv != -1 and best_lv + (0 if x == n - 1 else unit) > D:
                out &= ~(1 << (u - 1))
        return out

    @njit(nogil=True)
    def _max_output(levels, n):
        mx = levels[0, 0]
        for t in range(1, n):
            v = levels[t, 0]
            if v > mx:
                mx = v
        return mx

    @njit(nogil=True)
    def _dfs_exact(x, cost, n, a, D, unit, G, allowed_cache, watch_mask,
                   rows, levels, best, witness, nodes, pruned, stop):
        if stop[0]:
            return
        nodes[0] += 1
        if cost >= best[0]:
            pruned[0] += 1
            return
        if cost + (n - 1 - x) >= best[0]:
            pruned[3] += 1
            return
        if x == n:
            if _max_output(levels, n) == D:
                best[0] = cost
                for t in range(n):
                    witness[t] = rows[t]
            return
        mandatory = 1 | (1 << x)
        allowed = _dyn_allowed(x, allowed_cache[x], rows, levels, G,
                               watch_mask, D, unit, n)
        lim = x - 1
        if lim < 0:
            lim = 0
        for optional in range(1 << lim):
            if stop[0]:
                return
            if optional & ~allowed:
                continue
            row = mandatory | (optional << 1)
            new_cost = cost + _popcount(row) - 1
            if new_cost >= best[0]:
                pruned[0] += 1
                continue
            if not _valid_row(rows, x, row):
                pruned[2] += 1
                continue
            rows[x] = row
            _fill_levels(x, row, a, unit, levels)
            if levels[x, 0] > D:
                pruned[1] += 1
                continue
            if x == n - 1 and _max_output(levels, n) != D:
                pruned[1] += 1
                continue
            if x and _dormant_inactive(x, rows, levels, D, unit):
                pruned[4] += 1
                continue
            _dfs_exact(x + 1, new_cost, n, a, D, unit, G, allowed_cache,
                       watch_mask, rows, levels, best, witness, nodes,
                       pruned, stop)

    @njit(nogil=True)
    def _dfs_budget(x, cost, n, a, D, unit, G, allowed_cache, watch_mask,
                    rows, levels, best, witness, nodes, pruned, stop):
        if stop[0]:
            return
        nodes[0] += 1
        if cost >= best[0]:
            pruned[0] += 1
            return
        if cost + (n - 1 - x) >= best[0]:
            pruned[3] += 1
            return
        if x == n:
            best[0] = cost
            for t in range(n):
                witness[t] = rows[t]
            return
        mandatory = 1 | (1 << x)
        allowed = allowed_cache[x]
        lim = x - 1
        if lim < 0:
            lim = 0
        for optional in range(1 << lim):
            if stop[0]:
                return
            if optional & ~allowed:
                continue
            row = mandatory | (optional << 1)
            new_cost = cost + _popcount(row) - 1
            if new_cost >= best[0]:
                pruned[0] += 1
                continue
            if not _valid_row(rows, x, row):
                pruned[2] += 1
                continue
            rows[x] = row
            _fill_levels(x, row, a, unit, levels)
            if levels[x, 0] <= D:
                if x and _dormant_inactive(x, rows, levels, D, unit):
                    pruned[4] += 1
                else:
                    _dfs_budget(x + 1, new_cost, n, a, D, unit, G,
                                allowed_cache, watch_mask, rows, levels,
                                best, witness, nodes, pruned, stop)


def _set_stop(stop):
    stop[0] = 1


def run_dfs(a, D, unit, G, allowed_cache, watch_mask, n, exact,
            best_init, witness_init, timeout_s):
    """Drive the JIT kernel; returns the same record shape as the pure
    Python search (cost/rows/nodes/pruned/complete/status)."""
    a_np = np.asarray(a, dtype=np.int64)
    G_np = np.asarray(G, dtype=np.int64)
    allowed_np = np.asarray(allowed_cache, dtype=np.int64)
    watch_np = np.asarray(watch_mask, dtype=np.int64)
    rows = np.zeros(n, dtype=np.int64)
    levels = np.full((n, n), -1, dtype=np.int64)
    best = np.array([best_init], dtype=np.int64)
    witness = np.asarray(witness_init, dtype=np.int64)
    nodes = np.zeros(1, dtype=np.int64)
    pruned = np.zeros(5, dtype=np.int64)
    stop = np.zeros(1, dtype=np.int8)

    timer = None
    if timeout_s is not None:
        timer = threading.Timer(max(timeout_s, 1e-9), _set_stop, args=(stop,))
        timer.start()
    try:
        if exact:
            _dfs_exact(0, 0, n, a_np, D, unit, G_np, allowed_np, watch_np,
                       rows, levels, best, witness, nodes, pruned, stop)
        else:
            _dfs_budget(0, 0, n, a_np, D, unit, G_np, allowed_np, watch_np,
                        rows, levels, best, witness, nodes, pruned, stop)
    finally:
        if timer is not None:
            timer.cancel()
            timer.join()

    timed_out = bool(stop[0])
    found = best[0] != BIG
    names = ("cost_bound", "delay", "validity", "later_root", "dormant")
    return {
        "cost": math.inf if not found else int(best[0]),
        "rows": None if not found else tuple(int(r) for r in witness),
        "nodes": int(nodes[0]),
        "visited_nodes": int(nodes[0]),
        "complete": not timed_out,
        "status": "timeout" if timed_out else ("ok" if found else "infeasible"),
        "current_size": None if not found else int(best[0]),
        "pruned_nodes_by_rule": {nm: int(pruned[i]) for i, nm in enumerate(names)},
        "open_frontier_size": int(nodes[0]) if timed_out else 0,
        "replayed_maps": 0,
    }
