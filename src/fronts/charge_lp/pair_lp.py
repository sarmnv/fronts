"""Replacement pair LP with capped-suffix separation (note 03, PR1 pp. 7-8).

For outputs p<q, rows V and cap h, the ordinary Charge-LP's individual
tree constraints for p,q are REPLACED by pair constraints

    z_p + z_q <= w_p(T) + w_q(S)

over all V-h-suffix-compatible pairs (T, S).  The optimum
B_sf^{p,q,V,h} satisfies B_{<=} <= B_sf^{p,q,V,h} <= ... <= s_{<=}, so a
verified feasible charge of this LP is a rigorous lower bound on s_{<=}.

Separation: per-tree vector-signature tables (capped_suffix.vector_dp)
joined by the exact/prefix index; individual constraints for the other
outputs are separated by the usual weighted DP.  The final charge is
verified exactly (capacities, individual constraints, and absence of pair
violation via an exact-rational H recomputation).

Lossy warning: for V != V_all or h < N a separated pair may conflict
outside the abstraction and is never a CellMap witness.
"""
from __future__ import annotations

import math
from fractions import Fraction

from .capped_suffix import (
    build_pair_index, indexed_pair_min, vector_dp)
from .rational_replay import (
    _make_checker, _unverified_fields, _verified_fields,
    rationalize_weights)
from .separation import exact_weighted_min


def _norm(w):
    return {k: float(v) for k, v in w.items()}


def pair_separate(arrivals, D, p, q, V, h, weights):
    """Exact-rational separation for the pair formulation.

    ``weights`` maps (x, (u, v)) -> Fraction.  Returns
    (H, (T, S) or None): the min combined charge over V-h-compatible
    pairs and the attaining pair (as cell frozensets).
    """
    a = tuple(Fraction(v) for v in arrivals)
    wp = {(p, c): w for (x, c), w in weights.items() if x == p}
    wq = {(q, c): w for (x, c), w in weights.items() if x == q}
    Ap, _ = vector_dp(a, D, p, wp, V, h)
    Aq, _ = vector_dp(a, D, q, wq, V, h)
    if not Ap or not Aq:
        return None, None
    idx = build_pair_index(Aq)
    best = indexed_pair_min(Ap, idx)
    if best is None:
        return None, None
    return best[0], (best[1], best[2])


def verify_pair_charge(arrivals, D, specs, weights, numeric_B=None,
                       mu=None):
    """Exact verification of a charge for a disjoint pair partition.

    ``specs`` is a list of (p, q, V, h).  Checks nonnegativity/box, cell
    capacities (uniform c_max repair), individual tree constraints for
    every singleton output, and for each pair the absence of a pair
    violation via an exact H recomputation.  The verified bound is

        sum_{singletons x} min-charge_x  +  sum_P H_P .

    Returns the certificate dict (raises RuntimeError on failure).
    """
    a = tuple(Fraction(x) for x in arrivals)
    n = len(a)
    D = Fraction(D)
    mu = {x: Fraction(m) for x, m in (mu or {}).items()}
    in_pair = set()
    for p, q, _V, _h, _l in specs:
        in_pair.add(p)
        in_pair.add(q)
    for x in range(n):
        if x not in mu:
            mu[x] = Fraction(0) if x in in_pair else Fraction(1)
    for x in range(n):
        cover = mu[x]
        for p, q, _V, _h, lam in specs:
            if x == p or x == q:
                cover += lam
        if cover != 1:
            raise ValueError(
                f"cover identity violated for output {x}: {cover} != 1")
    rw = rationalize_weights(weights)
    for key, w in rw.items():
        if w < 0 or w > 1:
            raise RuntimeError(
                f"rational certificate violates box bounds at {key}: {w}")
    cell_charge = {}
    for (x, (u, v)), w in rw.items():
        if w:
            cell_charge[(u, v)] = cell_charge.get((u, v), Fraction(0)) + w
    c_max = max(cell_charge.values(), default=Fraction(0))
    if c_max > 1:
        scale = Fraction(1) / c_max
        rw = {k: (w * scale if w else w) for k, w in rw.items()}
    for v in range(1, n):
        for u in range(v):
            charge = sum((rw.get((x, (u, v)), Fraction(0))
                          for x in range(v, n)), Fraction(0))
            if charge > 1:
                raise RuntimeError(
                    f"rational certificate violates capacity {(u, v)}: "
                    f"{charge}")
    cover_total = Fraction(0)
    for x in range(n):
        mx = mu.get(x, Fraction(0))
        if mx == 0:
            continue
        cost, _tree = exact_weighted_min(a, D, x, rw)
        if cost is None:
            raise RuntimeError(f"no feasible tree for output {x} at {D}")
        cover_total += mx * min(cost, Fraction(x))   # z_x <= x box
    pair_terms = []
    for (p, q, V, h, lam) in specs:
        H, sigpair = pair_separate(a, D, p, q, V, h, rw)
        if H is None:
            raise RuntimeError("pair families infeasible under certificate")
        pair_terms.append((p, q, str(H), sigpair))
        cover_total += lam * H
    exact_B = cover_total
    gap = None
    if numeric_B is not None:
        gap = abs(float(exact_B) - numeric_B)
    return {
        "value": exact_B,
        "pair_terms": pair_terms,
        "numeric_consistency_gap": gap,
        "capacity_verified": True,
        "nonnegativity_verified": True,
        "box_verified": True,
        "separation_verified": True,
        "max_violation": 0,
    }


class _PairLP:
    """HiGHS cutting-plane LP for a disjoint pair partition (float CG).

    specs: list of (p, q, V, h); every paired output drops its individual
    tree constraints in favour of capped-suffix pair constraints; all
    other outputs keep theirs.  Separation rounds handle each pair
    independently (note 03 rev. 4 sec. 12.2)."""

    def __init__(self, arrivals, D, specs, mu=None):
        self.a = tuple(Fraction(x) for x in arrivals)
        self.n = len(self.a)
        self.D = Fraction(D)
        # specs entries: (p, q, V, h, lam); mu: per-output retained
        # individual weight.  Cover identity (note 03 rev. 5 sec. 13):
        #   mu_x + sum_{P containing x} lam_P = 1  for every output x.
        self.specs = [(p, q, tuple(sorted(V)), h, Fraction(lam))
                      for p, q, V, h, lam in specs]
        mu = dict(mu or {})
        in_pair = set()
        for p, q, _V, _h, _l in self.specs:
            in_pair.add(p)
            in_pair.add(q)
        self.mu = {}
        for x in range(self.n):
            default = Fraction(0) if x in in_pair else Fraction(1)
            self.mu[x] = Fraction(mu.get(x, default))
        for x in range(self.n):
            cover = self.mu[x]
            for p, q, _V, _h, lam in self.specs:
                if x == p or x == q:
                    cover += lam
            if cover != 1:
                raise ValueError(
                    f"cover identity violated for output {x}: "
                    f"mu + sum lambda = {cover} != 1")
        self.paired = {x for x in range(self.n) if self.mu[x] == 0}
        self.intervals = [(u, v) for v in range(1, self.n)
                          for u in range(v)]
        self.wkeys = [(x, I) for I in self.intervals
                      for x in range(I[1], self.n)]
        self.widx = {k: self.n + i for i, k in enumerate(self.wkeys)}
        self.nv = self.n + len(self.wkeys)
        self.rows = []       # (cols, vals, rhs)
        for I in self.intervals:
            self.rows.append(([self.widx[x, I] for x in range(I[1], self.n)],
                              [1.0] * (self.n - I[1]), 1.0))
        self.trees = {x: set() for x in range(self.n)}

    def add_tree(self, x, mask):
        if mask in self.trees[x]:
            return False
        self.trees[x].add(mask)
        cols = [x]
        vals = [1.0]
        iidx = {I: k for k, I in enumerate(self.intervals)}
        m, k = mask, 0
        while m:
            if m & 1:
                cols.append(self.widx[x, self.intervals[k]])
                vals.append(-1.0)
            m >>= 1
            k += 1
        self.rows.append((cols, vals, 0.0))
        return True

    def add_pair_cut(self, p, q, T, S):
        # z_p + z_q <= sum_{c in T} w_{p,c} + sum_{c in S} w_{q,c}
        # coefficients on the w VARIABLES are +/-1 (the w values at cut
        # time are irrelevant to the constraint semantics)
        cols = [p, q]
        vals = [1.0, 1.0]
        for c in sorted(T):
            cols.append(self.widx[p, c])
            vals.append(-1.0)
        for c in sorted(S):
            cols.append(self.widx[q, c])
            vals.append(-1.0)
        self.rows.append((cols, vals, 0.0))

    def solve(self, max_rounds=200, target=None, checker=None,
              seed_weights=None):
        import time
        import highspy
        from .separation import (
            INF, LevelSets, fast_weighted_min_nb)

        ls = LevelSets(self.a, self.D)
        iidx = {I: k for k, I in enumerate(self.intervals)}
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        inf = highspy.kHighsInf
        upper = [float(x) for x in range(self.n)] + [1.0] * len(self.wkeys)
        h.addVars(self.nv, [0.0] * self.nv, upper)
        h.changeColsCost(self.nv, list(range(self.nv)),
                         [-1.0] * self.n + [0.0] * len(self.wkeys))
        for cols, vals, rhs in self.rows:
            h.addRows(1, [-inf], [rhs], len(cols), [0, len(cols)],
                      cols, vals)
        highs_s = 0.0
        pair_sep_s = 0.0
        import numpy as np

        def push_rows():
            for cols, vals, rhs in self.rows[self._pushed:]:
                h.addRows(1, [-inf], [rhs], len(cols), [0, len(cols)],
                          cols, vals)
            self._pushed = len(self.rows)

        self._pushed = len(self.rows)
        if seed_weights is not None:
            # anchor the pair blocks BEFORE the first solve: a pair cut
            # taken from near-zero round-0 weights has ~zero coefficients
            # and pins z_p + z_q <= 0 permanently (the LP can never
            # escape, CG terminates at a value below B_<=).  Seeding
            # from the baseline charge avoids the degenerate cut.
            sw = {k: float(v) for k, v in seed_weights.items()}
            swf = {k: Fraction(v) for k, v in sw.items()}
            for x in range(self.n):
                if x in self.paired:
                    continue
                wd = np.zeros((self.n, self.n))
                for (xx, (u, v)), val in sw.items():
                    if xx == x:
                        wd[u, v] = val
                _cost, mask = fast_weighted_min_nb(ls, x, wd, iidx)
                if mask is not None:
                    self.add_tree(x, mask)
            for (p, q, V, hh, _lam) in self.specs:
                H, pair = pair_separate(self.a, self.D, p, q, V, hh, swf)
                if H is not None and pair is not None:
                    T, S = _trees_from_signatures(
                        self.a, self.D, p, q, V, hh, swf, pair)
                    self.add_pair_cut(p, q, T, S)
            push_rows()
        for rnd in range(max_rounds + 1):
            t0 = time.perf_counter()
            h.run()
            highs_s += time.perf_counter() - t0
            sol = h.getSolution()
            xv = sol.col_value
            B = -h.getObjectiveValue()
            if (target is not None and checker is not None
                    and B > target - 1 + 1e-6 and rnd % 2 == 0):
                ok, qv, cert = checker(
                    {k: xv[j] for k, j in self.widx.items()})
                if ok and qv > target - 1:
                    return {"value": qv, "numeric_B": B,
                            "certificate": cert,
                            "closed_early": True, "rounds": rnd,
                            "highs_s": highs_s,
                            "pair_sep_s": pair_sep_s}
            weights = {k: Fraction(xv[j]) for k, j in self.widx.items()}
            added = 0
            for (p, q, V, hh, _lam) in self.specs:
                zp, zq = xv[p], xv[q]
                if zp <= 1e-9 and zq <= 1e-9:
                    continue
                t0 = time.perf_counter()
                H, pair = pair_separate(self.a, self.D, p, q, V, hh,
                                        weights)
                pair_sep_s += time.perf_counter() - t0
                if H is not None and zp + zq > float(H) + 1e-7:
                    T, S = _trees_from_signatures(
                        self.a, self.D, p, q, V, hh, weights, pair)
                    self.add_pair_cut(p, q, T, S)
                    added += 1
            for x in range(self.n):
                if x in self.paired or xv[x] <= 1e-9:
                    continue
                wd = np.zeros((self.n, self.n))
                for (xx, (u, v)), j in self.widx.items():
                    if xx == x:
                        wd[u, v] = xv[j]
                cost, mask = fast_weighted_min_nb(ls, x, wd, iidx)
                if mask is not None and xv[x] > cost + 1e-7:
                    if self.add_tree(x, mask):
                        added += 1
            push_rows()
            if not added:
                return {"value": None, "numeric_B": B, "rounds": rnd,
                        "weights": {k: xv[j] for k, j in self.widx.items()},
                        "converged": True, "highs_s": highs_s,
                        "pair_sep_s": pair_sep_s}
            import os
            if os.environ.get("PAIR_LP_DEBUG"):
                print(f"  round {rnd}: B={B:.3f} added={added} "
                      f"rows={self.n_rows()}", flush=True)
        raise RuntimeError("pair LP round limit")

    def n_rows(self):
        return len(self.rows)


def _trees_from_signatures(arrivals, D, p, q, V, h, weights, sigpair):
    """Recover the attaining tree pair from signature tables."""
    a = tuple(Fraction(v) for v in arrivals)
    wp = {(p, c): w for (x, c), w in weights.items() if x == p}
    wq = {(q, c): w for (x, c), w in weights.items() if x == q}
    Ap, backp = vector_dp(a, D, p, wp, V, h)
    Aq, backq = vector_dp(a, D, q, wq, V, h)
    sa, sb = sigpair
    from .capped_suffix import rebuild_tree
    T = rebuild_tree((0, p, 0, sa), backp)
    S = rebuild_tree((0, q, 0, sb), backq)
    return T, S


def pair_lower_bound(arrivals, D, p=None, q=None, V=None, h=None,
                     rational=True, target=None, max_rounds=200,
                     specs=None, mu=None):
    """B_sf for one pair (p,q,V,h) or a disjoint partition ``specs``.

    specs: optional list of (p, q, V, h) overriding the single-pair
    arguments.  target: incumbent U; with rational=True the loop stops
    as soon as an exactly verified charge q > U - 1 exists (closure by
    integrality).
    """
    import time as _time
    from .solver import RootChargeLP
    if specs is None:
        lam = Fraction(1) - Fraction(mu or 0) if mu is not None else Fraction(1)
        specs = [(p, q, tuple(sorted(V)), h, lam)]
    lp = _PairLP(arrivals, D, specs, mu=mu)
    # seed weights: a converged baseline charge anchors both the
    # individual rows and the first pair cut (a zero-coefficient pair
    # cut from cold-start weights would pin z_p + z_q <= 0 forever)
    lp0 = RootChargeLP(arrivals, D)
    _B0, info0 = lp0.solve()
    checker = None
    if target is not None and rational:
        def checker(weights):
            try:
                cert = verify_pair_charge(arrivals, D, specs, weights, mu=mu)
            except (RuntimeError, ValueError, TypeError, KeyError):
                return False, None, None
            return True, cert["value"], cert
    t0 = _time.time()
    res = lp.solve(max_rounds=max_rounds, target=target, checker=checker,
                   seed_weights=info0["weights"])
    cg_s = _time.time() - t0
    out = {"n_lp": 1, "cg_s": round(cg_s, 3),
           "highs_s": round(res["highs_s"], 3),
           "pair_sep_s": round(res["pair_sep_s"], 3),
           "rounds": res.get("rounds")}
    if res.get("closed_early"):
        out["value"] = res["value"]
        out["certificate"] = res["certificate"]
        out["closed_early"] = True
        out.update(_verified_fields(res["numeric_B"], res["value"]))
        return out
    if not res.get("converged"):
        out.update(_unverified_fields())
        return out
    if rational:
        cert = verify_pair_charge(arrivals, D, specs,
                                  res["weights"], res["numeric_B"],
                                  mu=mu)
        out["value"] = cert["value"]
        out["certificate"] = cert
        out.update(_verified_fields(res["numeric_B"], cert["value"]))
    else:
        out["value"] = res["numeric_B"]
        out.update(_unverified_fields())
        out["numeric_cg_converged"] = True
        out["numeric_B"] = res["numeric_B"]
    return out
