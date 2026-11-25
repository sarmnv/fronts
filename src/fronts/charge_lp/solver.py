"""Charge LP solver: constraint generation over HiGHS.

The LP (paper Sec. III-A) has O(N^3) charge variables and exponentially
many tree constraints z_x <= sum_{I in T} w_{x,I}. Separation is the
weighted interval DP in ``separation.py``; each iteration adds all violated
trees (optionally in max-violation order, an ablation knob).
"""
from __future__ import annotations

import math
from fractions import Fraction

from .separation import LevelSets, fast_weighted_min, INF
from .pool import mask_root_level


class RootChargeLP:
    """Charge LP for a budget D; critical=y restricts output y to root
    level exactly D (exact-delay queries).

    pool: optional TreePool of constraints from earlier queries on the
    same profile; valid trees are pre-seeded into the LP.  Newly separated
    trees are written back, so the pool can be reused across budgets."""

    def __init__(self, arrivals, D, critical=None, initial_trees=1,
                 pool=None, sep="levels", pin_leaf=None, prune_dead=True):
        import time
        t_start = time.perf_counter()
        self.a_frac = tuple(Fraction(x) for x in arrivals)
        self.n = len(self.a_frac)
        self.D = Fraction(D)
        self.critical = critical
        self._sep = sep
        self._prune_dead = prune_dead
        self._pin = None
        if pin_leaf is not None:
            if critical is None:
                raise ValueError("pin_leaf requires a critical output")
            self._pin = pin_leaf  # validated after LevelSets scaling below
        self.intervals = [(u, v) for v in range(1, self.n) for u in range(v)]
        self.iidx = {I: k for k, I in enumerate(self.intervals)}
        self.trees = {x: set() for x in range(self.n)}
        self._pool = pool
        self._levels = LevelSets(self.a_frac, self.D)
        a_int = self._levels.a
        self._min_a = [0] * self.n
        m = None
        for i, v in enumerate(a_int):
            m = v if m is None or v < m else m
            self._min_a[i] = m
        self._root_k = None
        if self._pin is not None:
            # critical-pair formulation (plan Stage 2): the pinned leaf must
            # sit at an integral absolute depth D - a_v within [0, y]
            from .separation import SCALE
            dv = self._levels.D - a_int[self._pin]
            if (dv < 0 or dv % SCALE != 0
                    or dv // SCALE > self.critical):
                self.feasible = False
                self._lp_setup_s = time.perf_counter() - t_start
                self._pin = None
                return
            self._pin = (self._pin, dv // SCALE)
        elif critical is not None:
            from .separation import SCALE as _SCALE
            self._root_k = self._levels.lidx[0][critical].get(
                int(round(float(self.D) * _SCALE)))
        # dead-cell pruning: a w-variable exists only for cells realizable
        # by output x in at least one budget tree on [0,x]; cells with no
        # realizing output drop their capacity row too.  Realizability is
        # one zero-weight depth-DP pass per output, cached per
        # (LevelSets, x) so repeated LPs on the same (profile, D) reuse it.
        if self._prune_dead:
            import numpy as _np
            from .separation import realizable_cells
            cache = getattr(self._levels, "_realizable", None)
            if cache is None:
                cache = {}
                self._levels._realizable = cache
            for x in range(self.n):
                if x not in cache:
                    wd0 = _np.zeros((self.n, self.n))
                    cache[x] = realizable_cells(
                        self._levels.a, self._levels.D, x, wd0, self.iidx,
                        self._min_a)
            self._realizable = cache
        else:
            self._realizable = None
        self.wkeys = [(x, I) for I in self.intervals
                      for x in range(I[1], self.n)
                      if self._realizable is None
                      or I in self._realizable[x]]
        self.widx = {key: self.n + j for j, key in enumerate(self.wkeys)}
        self.nv = self.n + len(self.wkeys)
        self.rhs = []
        self._rows = []           # per-row (cols, vals), incremental CSR
        self.nr = 0
        for I in self.intervals:  # capacities sum_x w_{x,I} <= 1
            cols = [self.widx[x, I] for x in range(I[1], self.n)
                    if (x, I) in self.widx]
            if not cols:
                continue          # dead cell: no output can use it
            self._rows.append((cols, [1.0] * len(cols)))
            self.rhs.append(1.0)
            self.nr += 1
        if pool is not None:
            for x, mask in pool.filter(self.n, self.D, critical):
                self.add_tree(x, mask)
        for x in range(self.n):  # initial trees
            cost, mask = self._wm(x, {})
            if mask is None:
                self.feasible = False
                self._lp_setup_s = time.perf_counter() - t_start
                return
            self.add_tree(x, mask)
        # ablation knob: extra diverse initial trees via deterministic
        # weight perturbation (ties break differently per pattern)
        for extra in range(initial_trees - 1):
            pattern = {(x, I): ((I[0] + I[1] + x + extra) % 3) * 1e-6
                       for I in self.intervals for x in range(I[1], self.n)}
            for x in range(self.n):
                _, mask = self._wm(x, pattern)
                if mask is not None:
                    self.add_tree(x, mask)
        self.feasible = True
        self._lp_setup_s = time.perf_counter() - t_start

    def add_tree(self, x, mask):
        if mask in self.trees[x]:
            return False
        self.trees[x].add(mask)
        if self._pool is not None:
            self._pool.add(x, mask, mask_root_level(
                mask, self.intervals, self.n, self.a_frac))
        cols = [x]
        vals = [1.0]
        m, k = mask, 0
        while m:
            if m & 1:
                cols.append(self.widx[x, self.intervals[k]])
                vals.append(-1.0)
            m >>= 1
            k += 1
        self._rows.append((cols, vals))
        self.rhs.append(0.0)
        self.nr += 1
        return True

    def _row_arrays(self, row_idx):
        return self._rows[row_idx]

    def _wm(self, x, weights):
        root_k = self._root_k if x == self.critical else None
        if self._pin is None and root_k is None and x == self.critical:
            return INF, None  # level D not attainable on the critical output
        if self._pin is not None and x == self.critical:
            # critical-pair pin: leaf pinned at absolute depth -> depth DP
            # (the level-based kernel cannot express leaf pins)
            import numpy as np
            from .separation import fast_weighted_min_depth
            wd = np.zeros((self.n, self.n), dtype=np.float64)
            for (xx, (u, v)), val in weights.items():
                if xx == x:
                    wd[u, v] = val
            return fast_weighted_min_depth(self._levels.a, self._levels.D,
                                           x, wd, self.iidx, self._min_a,
                                           pin=self._pin)
        if self._sep == "depth" and root_k is None:
            # budget-only depth DP (exact root pinning still uses the
            # level-based path)
            import numpy as np
            from .separation import fast_weighted_min_depth
            wd = np.zeros((self.n, self.n), dtype=np.float64)
            for (xx, (u, v)), val in weights.items():
                if xx == x:
                    wd[u, v] = val
            return fast_weighted_min_depth(self._levels.a, self._levels.D,
                                           x, wd, self.iidx, self._min_a)
        from .separation import HAVE_NUMBA, fast_weighted_min_nb
        if HAVE_NUMBA:
            import numpy as np
            wd = np.zeros((self.n, self.n), dtype=np.float64)
            for (xx, (u, v)), val in weights.items():
                if xx == x:
                    wd[u, v] = val
            root_val = None
            if root_k is not None:
                lst = self._levels.lev[0][x]
                if root_k >= len(lst):
                    return INF, None
                root_val = lst[root_k]
            return fast_weighted_min_nb(self._levels, x, wd, self.iidx,
                                        root_val)
        return fast_weighted_min(self._levels, x, self.iidx, weights, root_k)

    def solve(self, maxiter=10000, maxviol=False, target=None, checker=None,
              threads=1, plateau_stop=None, max_rounds=None):
        """Constraint generation.  If target and checker are given, the
        loop stops as soon as the float bound crosses target-1 and the
        checker (rationalize + exact separation) confirms a feasible
        charge q > target-1: then s(D) = target by integrality, without
        solving the LP to optimality.

        threads: HiGHS thread count (publication runs keep 1; this HiGHS
        build misbehaves with threads>1 -- kept for API compatibility).
        plateau_stop: stop when B has not DECREASED by more than 1e-7 over
        ``plateau_stop`` consecutive rounds (CG tightens a relaxation, so
        B is nonincreasing).  max_rounds: hard cap on separation rounds;
        the final weights are still verified by the caller, so the
        returned bound stays a verified_feasible_charge -- this trades
        bound strength for a bounded runtime on points that cannot be
        certificate-closed anyway."""
        if not self.feasible:
            return math.inf, None
        import time
        import highspy

        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", threads)
        inf = highspy.kHighsInf
        nv = self.nv
        t_setup = time.perf_counter()
        # explicit redundant box bounds (doc Lemma 4.5): 0 <= w <= 1,
        # 0 <= z_x <= x.  They do not change the relevant feasible region
        # but are verified directly alongside capacity/nonnegativity.
        upper = [inf] * nv
        for j in range(self.n):
            upper[j] = float(j)          # z_x <= x
        for j in range(self.n, nv):
            upper[j] = 1.0               # w_{x,I} <= 1
        h.addVars(nv, [0.0] * nv, upper)
        costs_obj = [-1.0 if x < self.n else 0.0 for x in range(nv)]
        h.changeColsCost(nv, list(range(nv)), costs_obj)
        for r in range(self.nr):
            cols, vals = self._rows[r]
            h.addRows(1, [-inf], [self.rhs[r]], len(cols), [0, len(cols)],
                      cols, vals)
        lp_setup_s = self._lp_setup_s + (time.perf_counter() - t_setup)
        highs_s = 0.0
        separation_s = 0.0
        sep_calls = 0
        sep_skipped = 0
        best_B = -math.inf
        stall = 0

        for iteration in range(maxiter):
            t0 = time.perf_counter()
            h.run()
            highs_s += time.perf_counter() - t0
            sol = h.getSolution()
            xv = sol.col_value
            B = -h.getObjectiveValue()
            # CG tightens a relaxation: B is NONINCREASING as cuts are
            # added, so "improvement" means a significant DECREASE
            if B < best_B - 1e-7 or best_B == -math.inf:
                best_B = B
                stall = 0
            else:
                stall += 1
            weights = {key: xv[j] for key, j in self.widx.items()}
            if (target is not None and checker is not None
                    and B > target - 1 + 1e-6
                    and iteration % 3 == 0):
                ok, q, cert = checker(weights)
                if ok and q > target - 1:
                    timers = {"lp_setup_s": lp_setup_s, "highs_s": highs_s,
                              "separation_s": separation_s}
                    info = {
                        "weights": weights,
                        "z": [xv[x] for x in range(self.n)],
                        "iterations": iteration,
                        "tree_counts": {x: len(self.trees[x])
                                        for x in range(self.n)},
                        "lp_objective": B,
                        "closed_early": True,
                        "early_value": q,
                        "certificate": cert,
                        "sep_calls": sep_calls,
                        "sep_skipped": sep_skipped,
                        **timers,
                    }
                    return B, info
            t0 = time.perf_counter()
            viol = []
            for x in range(self.n):
                if xv[x] <= 1e-9:
                    # z_x = 0 with nonnegative weights satisfies z_x <= w_x(T)
                    # for every tree T; the separation call cannot produce a
                    # violated cut.  (plan: docs/lp_acceleration_plan.md 1.7)
                    sep_skipped += 1
                    continue
                sep_calls += 1
                cost, mask = self._wm(x, weights)
                if mask is not None and xv[x] > cost + 1e-7:
                    viol.append((xv[x] - cost, x, mask))
            separation_s += time.perf_counter() - t0
            if maxviol:
                viol.sort(reverse=True)
            added = 0
            for _, x, mask in viol:
                if self.add_tree(x, mask):
                    cols, vals = self._rows[self.nr - 1]
                    h.addRows(1, [-inf], [0.0], len(cols), [0, len(cols)],
                              cols, vals)
                    added += 1
            if not added:
                timers = {"lp_setup_s": lp_setup_s, "highs_s": highs_s,
                          "separation_s": separation_s}
                info = {
                    "weights": weights,
                    "z": [xv[x] for x in range(self.n)],
                    "iterations": iteration,
                    "tree_counts": {x: len(self.trees[x])
                                    for x in range(self.n)},
                    "lp_objective": B,
                    "sep_calls": sep_calls,
                    "sep_skipped": sep_skipped,
                    **timers,
                }
                return B, info
            if plateau_stop is not None and stall >= plateau_stop:
                # tailing-off: further rounds buy almost no bound.  Exit;
                # the caller's normal verification path certifies the
                # best charge seen (verified_feasible_charge semantics).
                timers = {"lp_setup_s": lp_setup_s, "highs_s": highs_s,
                          "separation_s": separation_s}
                info = {
                    "weights": weights,
                    "z": [xv[x] for x in range(self.n)],
                    "iterations": iteration,
                    "tree_counts": {x: len(self.trees[x])
                                    for x in range(self.n)},
                    "lp_objective": B,
                    "sep_calls": sep_calls,
                    "sep_skipped": sep_skipped,
                    "plateau": True,
                    "stall_rounds": stall,
                    **timers,
                }
                return B, info
            if max_rounds is not None and iteration + 1 >= max_rounds:
                timers = {"lp_setup_s": lp_setup_s, "highs_s": highs_s,
                          "separation_s": separation_s}
                info = {
                    "weights": weights,
                    "z": [xv[x] for x in range(self.n)],
                    "iterations": iteration,
                    "tree_counts": {x: len(self.trees[x])
                                    for x in range(self.n)},
                    "lp_objective": B,
                    "sep_calls": sep_calls,
                    "sep_skipped": sep_skipped,
                    "capped": True,
                    **timers,
                }
                return B, info
        raise RuntimeError("constraint generation iteration limit")
