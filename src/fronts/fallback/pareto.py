"""One-pass Pareto enumeration over the whole achievable spectrum.

Instead of re-enumerating the valid-network tree once per delay D
(``cellmap_optimize``), walk it ONCE and maintain the exact-delay map
d -> (min cost, witness) over the full spectrum D(a) at the same time.

Pruning (all sound for the exact map; see supplement for the per-delay
proofs -- the rules are the ones from fallback/search.py with the global
bound d_max in place of a per-query D):
  - validity / companion cells           (cellmap.model.valid_row);
  - delay bound: a partial output level above d_max can never complete;
  - cost+delay map prune: a branch with completion-cost lower bound K
    and partial output level L cannot improve the map if every
    achievable delay d >= L is already witnessed with best[d] <= K
    (a completion would land on some d >= L with cost >= K >= best[d]);
  - static and activity-aware dormant rules with the d_max bound.

The per-D delay test (levels[x][0] > D) is LOST in one-pass mode -- that
is the price of a single walk.  Measured on the half-integer N=12 bench
profile: the one-pass walk did NOT exhaust in 90s (~1.2M nodes, ~580M
candidate iterations) while the per-point pipeline certifies the whole
front in ~8s -- the per-D bound is the workhorse of the per-point search
and the map prune (max over witnessed tail) stays loose for small L.
Seeding the map with the free lattice/tail witnesses does not change the
picture.  So this module is a correct reference/experiment, NOT wired
into build_exact_front; revisit only with a fundamentally stronger
map-level bound.

Not a replacement for certified_point: on timeout the map carries
incumbent witnesses (sound uppers) but no LP lower bounds -- close the
remaining points through the normal oracle with these as uppers.
"""
from __future__ import annotations

import math
import os
import signal
import threading
from bisect import bisect_left
from fractions import Fraction

from fronts.cellmap.model import F, valid_row, evaluate_rows as _ev


class _SearchTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise _SearchTimeout()


def pareto_enumeration(arrivals, timeout_s=None, support_cells=None):
    """Exact-delay Pareto map over the full achievable spectrum.

    Returns {"map": {D: (cost, rows)}, "complete": bool, "nodes": int,
    "pruned": {...}, "spectrum": [...]}.  On timeout the map holds the
    incumbents witnessed so far and complete=False.
    """
    from fronts.classify import classify

    a_frac = tuple(F(x) for x in arrivals)
    n = len(a_frac)
    scale = 1
    for x in a_frac:
        scale = scale * x.denominator // math.gcd(scale, x.denominator)
    a = tuple(int(x * scale) for x in a_frac)
    unit = scale

    zm = classify(a_frac)
    spec_frac = sorted(zm.delays)
    m = len(spec_frac)
    spec = [int(d * scale) for d in spec_frac]
    d_max = spec[-1]

    # static level table G (min subtree level), as in search.py
    G = [[0] * n for _ in range(n)]
    for u in range(n):
        G[u][u] = a[u]
    for length in range(2, n + 1):
        for u in range(0, n - length + 1):
            v = u + length - 1
            G[u][v] = min(unit + max(G[u][z - 1], G[z][v])
                          for z in range(u + 1, v + 1))

    forbidden = set()
    if os.environ.get("PREFIXGEN_DISABLE_DORMANT") != "1":
        for v in range(1, n):
            for u in range(1, v):
                eta = 0 if v == n - 1 else 1
                if G[u][v] + eta * unit > d_max:
                    forbidden.add((u, v))
    if support_cells is not None:
        for v in range(1, n):
            for u in range(1, v):
                if (u, v) not in support_cells:
                    forbidden.add((u, v))
    watch = {}
    for v in range(1, n):
        for u in range(1, v):
            eta = 0 if v == n - 1 else 1
            if G[u][v] + (eta + 1) * unit > d_max and (u, v) not in forbidden:
                watch.setdefault(v, []).append(u)
    allowed_cache = [0] * n
    for x in range(1, n):
        mask = 0
        for s in range(1, x):
            if (s, x) not in forbidden:
                mask |= 1 << (s - 1)
        allowed_cache[x] = mask

    best = [None] * m                    # best[i] = min cost at spec[i]
    witness = [None] * m
    suffix_max = [math.inf] * (m + 1)    # suffix_max[i] = max(best[i:])
    open_d = set(spec)                   # delays not yet witnessed
    rows = [0] * n
    levels = [None] * n
    nodes = 0
    pruned = {"map": 0, "cost_bound": 0, "delay": 0,
              "validity": 0, "later_root": 0, "dormant": 0}

    def fill_levels(x, row):
        lv = [None] * (x + 1)
        lv[x] = a[x]
        prev = x
        prev_lv = a[x]
        for y in range(x - 1, -1, -1):
            if not (row >> y) & 1:
                continue
            other = levels[prev - 1][y]
            cur = unit + (prev_lv if prev_lv >= other else other)
            lv[y] = cur
            prev_lv = cur
            prev = y
        levels[x] = lv

    def dormant_inactive(x):
        if x == 0:
            return False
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
            if not (src_mask >> y) & 1 or (chain >> y) & 1:
                continue
            lv = levels[x][y]
            if lv is not None and lv + 2 * unit > d_max:
                return True
        return False

    def dyn_allowed(x, allowed):
        ws = watch.get(x)
        if not ws or x < 2:
            return allowed
        out = allowed
        for u in ws:
            if not (out >> (u - 1)) & 1:
                continue
            best_lv = None
            for z in range(u + 1, x + 1):
                zrow = z - 1
                if zrow == u - 1 or (zrow == 0 and u == 0):
                    lv = 0
                elif zrow < u:
                    lv = None
                elif (rows[zrow] >> u) & 1 and levels[zrow][u] is not None:
                    lv = levels[zrow][u]
                else:
                    lv = None
                if lv is None:
                    continue
                rv = G[z][x]
                cur = unit + (lv if lv >= rv else rv)
                if best_lv is None or cur < best_lv:
                    best_lv = cur
            if best_lv is not None and \
                    best_lv + (0 if x == n - 1 else unit) > d_max:
                out &= ~(1 << (u - 1))
        return out

    def max_output_upto(x):
        mx = levels[0][0]
        for t in range(1, x + 1):
            v = levels[t][0]
            if v > mx:
                mx = v
        return mx

    def note(d_scaled, cost):
        i = bisect_left(spec, d_scaled)
        if i >= m or spec[i] != d_scaled:
            return                     # not an achievable delay: no map slot
        if best[i] is not None and best[i] <= cost:
            return
        best[i] = cost
        witness[i] = tuple(rows)
        open_d.discard(d_scaled)
        run = -1
        for j in range(m - 1, -1, -1):
            v = best[j]
            if v is None:
                run = -1
            elif run == -1 or v > run:
                run = v
            suffix_max[j] = run

    def map_prune(K, L):
        """True when no completion of this branch can improve the map:
        every achievable delay >= L is witnessed with best <= K."""
        i = bisect_left(spec, L)
        if i >= m:
            return True                # L above the whole spectrum
        if any(d >= L for d in open_d):
            return False               # an unwitnessed delay may host it
        return K >= suffix_max[i]

    # seed the map with the free zones (equality lattice + tail DP):
    # the map prune needs ALL delays >= L witnessed to fire, and these
    # witnesses cost nothing -- without them the early search runs
    # effectively unpruned
    from fronts.build import equality_front, tail_front
    _saved = list(rows)
    for pt in equality_front(a_frac) + tail_front(a_frac):
        if pt.witness is None:
            continue
        c, outs, _ = _ev(list(pt.witness), a_frac)
        if c == pt.size:
            for i in range(n):
                rows[i] = pt.witness[i]
            note(int(max(outs) * scale), c)
    for i in range(n):
        rows[i] = _saved[i]

    def dfs(x, cost, L):
        nonlocal nodes
        nodes += 1
        K = cost + (n - 1 - x)
        if map_prune(K, L):
            pruned["map"] += 1
            return
        # in-loop cost threshold: valid ONLY when no unwitnessed delay
        # >= L remains (otherwise a completion could land on one); the
        # map_prune above guarantees the witnessed bound is beatable
        has_open = any(d >= L for d in open_d)
        floor = suffix_max[bisect_left(spec, L)] if not has_open else math.inf
        if x == n:
            note(L, cost)
            return
        mandatory = 1 | (1 << x)
        allowed = dyn_allowed(x, allowed_cache[x])
        lim = max(0, x - 1)
        for optional in range(1 << lim):
            row = mandatory | (optional << 1)
            new_cost = cost + row.bit_count() - 1
            if new_cost >= floor:
                pruned["cost_bound"] += 1
                continue
            if not valid_row(rows, x, row):
                pruned["validity"] += 1
                continue
            rows[x] = row
            fill_levels(x, row)
            lx = levels[x][0]
            if lx > d_max:
                pruned["delay"] += 1
                continue
            L2 = L if L >= lx else lx
            if x and dormant_inactive(x):
                pruned["dormant"] += 1
                continue
            dfs(x + 1, new_cost, L2)

    timed_out = False
    use_alarm = (timeout_s is not None
                 and threading.current_thread() is threading.main_thread())
    prev_handler = prev_timer = None
    if use_alarm:
        prev_handler = signal.getsignal(signal.SIGALRM)
        signal.signal(signal.SIGALRM, _alarm)
    try:
        if use_alarm:
            prev_timer = signal.setitimer(signal.ITIMER_REAL,
                                          max(timeout_s, 1e-9))
        dfs(0, 0, 0)
    except _SearchTimeout:
        timed_out = True
    finally:
        if use_alarm:
            signal.setitimer(signal.ITIMER_REAL, *(prev_timer or (0.0, 0.0)))
            signal.signal(signal.SIGALRM, prev_handler)

    out = {}
    for i, d in enumerate(spec_frac):
        if best[i] is not None:
            out[str(d)] = (best[i], witness[i])
    return {"map": out, "complete": not timed_out, "nodes": nodes,
            "pruned": dict(pruned), "spectrum": [str(d) for d in spec_frac]}
