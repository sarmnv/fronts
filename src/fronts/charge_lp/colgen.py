"""Dual column generation for the budget Charge-LP (plan Stage 4).

Dantzig-Wolfe view: the dual of the budget Charge-LP distributes one
unit of mass over each output's admissible trees; a cell pays the
maximum fractional usage across outputs:

    min  sum_I mu_I
    s.t. sum_{T in pool_x} lambda_{x,T} >= 1        (cover rows, all x)
         mu_I >= sum_{T ni I} lambda_{x,T}          (link rows, (x, I))
         lambda, mu >= 0

The restricted master (RMP) keeps a small pool of tree columns per
output; pricing asks, per output x, for the min-charge tree under the
link-row duals pi_{x,I} and adds the column when its charge falls below
the cover-row dual alpha_x.  At convergence the RMP duals ARE a primal
charge (w = pi, z = alpha) feasible for every tree -- the exact
rational verification at the end yields the same verified_feasible_charge
certificate semantics as the primal cutting-plane solver.

The master never grows in rows, columns are O(N)-sparse, and tree
columns stay valid across larger budgets (warm pools over D).
"""
from __future__ import annotations

import math
from fractions import Fraction


class ColGen:
    """Column-generation solver for one budget query."""

    def __init__(self, arrivals, D, initial_trees=2):
        import numpy as np
        from .separation import LevelSets, fast_weighted_min_nb
        self.a = tuple(Fraction(x) for x in arrivals)
        self.n = len(self.a)
        self.D = Fraction(D)
        self.intervals = [(u, v) for v in range(1, self.n)
                          for u in range(v)]
        self.iidx = {I: k for k, I in enumerate(self.intervals)}
        self.cells = [I for I in self.intervals]          # mu columns
        self.cidx = {I: j for j, I in enumerate(self.cells)}
        # row layout: cover rows 0..n-1, then link rows per (x, I)
        self.links = [(x, I) for x in range(self.n) for I in self.intervals
                      if x >= I[1]]
        self.lidx = {li: self.n + k for k, li in enumerate(self.links)}
        self.nrows = self.n + len(self.links)
        self.ls = LevelSets(self.a, self.D)
        self.pool = {x: [] for x in range(self.n)}   # list of tree masks
        # seed pools with cheap trees (deterministic perturbation)
        for extra in range(initial_trees):
            wd = np.zeros((self.n, self.n))
            if extra:
                wd += 1e-6 * extra
            for x in range(self.n):
                _c, mask = fast_weighted_min_nb(self.ls, x, wd, self.iidx)
                if mask is not None:
                    self.pool[x].append(mask)

    # -- HiGHS RMP ------------------------------------------------------
    def _build(self):
        import highspy
        inf = highspy.kHighsInf
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.setOptionValue("primal_feasibility_tolerance", 1e-9)
        h.setOptionValue("dual_feasibility_tolerance", 1e-9)
        # rows first: cover rows (>= 1) and link rows (>= 0)
        lower = [1.0] * self.n + [0.0] * len(self.links)
        upper = [1.0] * self.n + [inf] * len(self.links)
        h.addRows(self.nrows, lower, upper, 0,
                  [0] * (self.nrows + 1), [], [])
        num_mu = len(self.cells)
        starts = []
        idx = []
        val = []
        # mu columns: cost 1, coeff 1 in each link row (x, I)
        for j, I in enumerate(self.cells):
            starts.append(len(idx))
            for x in range(I[1], self.n):
                idx.append(self.lidx[x, I])
                val.append(1.0)
        starts.append(len(idx))
        h.addCols(num_mu, [1.0] * num_mu, [0.0] * num_mu,
                  [inf] * num_mu, len(idx), starts, idx, val)
        self._h = h
        self._colcount = num_mu
        for x in range(self.n):
            for mask in self.pool[x]:
                self._add_col(x, mask)

    def _add_col(self, x, mask):
        import highspy
        h = self._h
        inf = highspy.kHighsInf
        entries = [(x, 1.0)]           # cover row: +lambda >= 1
        m, k = mask, 0
        while m:
            if m & 1:
                I = self.intervals[k]
                entries.append((self.lidx[x, I], -1.0))  # mu_I - lam >= 0
            m >>= 1
            k += 1
        rows = [r for r, _v in entries]
        vals = [v for _r, v in entries]
        h.addCols(1, [0.0], [0.0], [inf], len(rows), [0, len(rows)], rows, vals)
        self._colcount += 1

    # -- main loop ------------------------------------------------------
    def solve(self, max_rounds=1000, verbose=False):
        import time
        import highspy
        import numpy as np
        from .separation import fast_weighted_min_nb

        self._build()
        h = self._h
        highs_s = 0.0
        price_s = 0.0
        for rnd in range(max_rounds + 1):
            t0 = time.perf_counter()
            h.run()
            highs_s += time.perf_counter() - t0
            if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
                raise RuntimeError(
                    f"RMP status {h.getModelStatus()}")
            sol = h.getSolution()
            mu_val = sum(sol.col_value[j] for j in range(len(self.cells)))
            duals = sol.row_dual
            added = 0
            t0 = time.perf_counter()
            for x in range(self.n):
                alpha = duals[x]
                if alpha <= 1e-12:
                    continue
                wd = np.zeros((self.n, self.n))
                for (xx, I) in [li for li in self.links if li[0] == x]:
                    d = duals[self.lidx[xx, I]]
                    wd[I[0], I[1]] = d if d > 0 else 0.0
                cost, mask = fast_weighted_min_nb(self.ls, x, wd,
                                                  self.iidx)
                if mask is None:
                    raise RuntimeError(
                        f"pricing infeasible for output {x}")
                if cost < float(alpha) - 1e-7:
                    if mask not in self.pool[x]:
                        self.pool[x].append(mask)
                        self._add_col(x, mask)
                        added += 1
            price_s += time.perf_counter() - t0
            if verbose:
                print(f"  round {rnd}: mu={mu_val:.6f} added={added}",
                      flush=True)
            if not added:
                # converged: RMP duals are a primal charge candidate
                weights = {}
                for (x, I) in self.links:
                    d = duals[self.lidx[x, I]]
                    if d > 0:
                        weights[(x, I)] = float(d)
                z = [max(0.0, duals[x]) for x in range(self.n)]
                return {"value": mu_val, "weights": weights, "z": z,
                        "rounds": rnd, "highs_s": highs_s,
                        "price_s": price_s, "cols": self._colcount}
        raise RuntimeError("column generation round limit")


def colgen_lower_bound(arrivals, D, rational=True, max_denominator=10 ** 6):
    """Budget lower bound via column generation with exact verification.

    Returns the same field scheme as budget_lower_bound: the certificate
    is a verified_feasible_charge (verified exactly after convergence),
    so the value is a rigorous lower bound on s_{<=}(D).
    """
    import time as _time
    from .rational_replay import (
        _unverified_fields, _verified_fields, verify_certificate)

    t0 = _time.time()
    cg = ColGen(arrivals, D)
    res = cg.solve()
    cg_s = _time.time() - t0
    out = {"cg_s": round(cg_s, 3),
           "highs_s": round(res["highs_s"], 3),
           "price_s": round(res["price_s"], 3),
           "rounds": res["rounds"], "cols": res["cols"]}
    if rational:
        t0 = _time.time()
        cert = verify_certificate(arrivals, D, res["weights"],
                                  res["value"], z_numeric=res["z"])
        rep = _time.time() - t0
        out["certificate"] = cert
        out["value"] = cert["value"]
        out["replay_s"] = round(rep, 3)
        out.update(_verified_fields(res["value"], cert["value"]))
    else:
        out["value"] = res["value"]
        out.update(_unverified_fields())
        out["numeric_cg_converged"] = True
        out["numeric_B"] = res["value"]
    return out
