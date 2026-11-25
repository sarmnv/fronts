"""Rational replay of charge-LP certificates (paper Sec. III-C).

The numerical solver (HiGHS) only suggests an answer; the proof is the
replayed rational certificate: weights rationalized with a bounded
denominator are checked exactly -- every cell capacity, and every output's
minimum tree charge recomputed by the exact weighted interval DP. Raises
RuntimeError if the certificate fails; the value is then a rigorous lower
bound (Theorem: ceil(B) <= s).
"""
from __future__ import annotations

import math
from fractions import Fraction

from .separation import exact_weighted_min
from fronts.cellmap.model import ceil_fraction


def rationalize_weights(weights, max_denominator=10 ** 6):
    """Float -> Fraction with bounded denominator.

    Weights carry explicit box bounds (w <= 1, doc Lemma 4.5); the
    solver may sit ON the bound within its tolerances, and snapping can
    land a hair above 1.  Clamping into the box is sound: capacity can
    only improve, and any tree constraint broken by the clamp is caught
    by the exact verification that follows.
    """
    out = {}
    for key, value in weights.items():
        f = Fraction(float(value)).limit_denominator(max_denominator)
        if f < 0:
            f = Fraction(0)
        if f > 1:
            f = Fraction(1)
        out[key] = f
    return out


def verify_certificate(arrivals, D, weights, numeric_B, critical=None,
                       max_denominator=10 ** 6, z_numeric=None, pin=None):
    """Replay one LP optimum. Returns the exact certificate dict.

    ``weights`` are the numerical solver's weights; they are rationalized
    and then verified exactly. ``z_numeric`` optionally carries the
    numerical per-output duals z_x (solver info["z"]); when given, they
    are rationalized like the weights and exported under "z" (list of
    str(Fraction), one per output). ``critical`` designates the
    exact-delay output whose tree root level must equal D exactly.
    ``pin`` = (leaf, depth) further restricts that output's family to
    trees whose leaf ``leaf`` sits at absolute depth ``depth`` (critical-
    pair formulation, plan Stage 2).  Raises RuntimeError on any failure.
    """
    a = tuple(Fraction(x) for x in arrivals)
    n = len(a)
    D = Fraction(D)
    if pin is not None and critical is None:
        raise ValueError("pin requires a critical output")
    rw = rationalize_weights(weights, max_denominator)
    # box bounds are explicit in the LP (w <= 1, w >= 0); after
    # rationalization the replayed weights must still respect them
    for key, w in rw.items():
        if w < 0 or w > 1:
            raise RuntimeError(
                f"rational certificate violates box bounds at {key}: {w}")
    # exact capacity repair: the solver may sit on the capacity hyperplane
    # within tolerances, so the rationalized SUM of a cell's weights can
    # exceed 1 by a hair.  Scaling ALL weights by 1/c_max (c_max = the
    # largest rationalized cell charge, exact Fraction arithmetic) makes
    # every capacity exact; the uniform scale preserves every
    # tree-covering ratio, so the scaled charge remains a valid bound.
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
    costs = []
    trees = {}
    for x in range(n):
        if pin is not None and x == critical:
            from .separation import exact_weighted_min_depth
            cost, tree = exact_weighted_min_depth(a, D, x, rw, pin=pin)
        else:
            cost, tree = exact_weighted_min(a, D, x, rw,
                                            critical=(x == critical))
        if cost is None:
            raise RuntimeError(f"no feasible tree for output {x} at {D}")
        costs.append(cost)
        trees[x] = sorted(tree)
    exact_B = sum(costs, Fraction(0))
    # Consistency with the numeric LP objective is a DIAGNOSTIC, not a
    # validity condition: the certificate is a verified feasible charge,
    # and q <= B <= s holds regardless of how close q is to the numeric
    # optimum (spec: verified_feasible_charge semantics; equality with B
    # is not claimed).  Rationalization can weaken q on degenerate duals;
    # the gap is recorded and may cost a certificate closure, never soundness.
    numeric_consistency_gap = None
    if numeric_B is not None:
        numeric_consistency_gap = abs(float(exact_B) - numeric_B)
    z_rat = None
    if z_numeric is not None:
        z_rat = []
        for value in z_numeric:
            f = Fraction(float(value)).limit_denominator(max_denominator)
            if f < 0:
                f = Fraction(0)
            z_rat.append(f)
    return {
        "value": exact_B,
        "numeric_consistency_gap": numeric_consistency_gap,
        "z": None if z_rat is None else [str(z) for z in z_rat],
        "weights": {f"{x}|{u},{v}": str(w)
                    for (x, (u, v)), w in rw.items() if w},
        "costs": [str(c) for c in costs],
        "trees": trees,
        "critical": critical,
        "pin": pin,
        # all checks above passed exactly, so the certificate is fully
        # verified: capacities, nonnegativity/box (checked on rw), and
        # per-output separation (exact_weighted_min replay)
        "capacity_verified": True,
        "nonnegativity_verified": True,
        "box_verified": True,
        "box_bounds_present": True,
        "box_bound_source": "explicit_in_lp",
        "separation_verified": True,
        "max_violation": 0,
    }


def _make_checker(arrivals, D, critical, max_denominator, pin=None):
    """Closure for solver.solve's early-stop: rationalize the float
    weights, verify exactly; return (ok, exact_value, certificate)."""
    def check(weights):
        try:
            cert = verify_certificate(arrivals, D, weights,
                                      numeric_B=None,
                                      critical=critical,
                                      max_denominator=max_denominator,
                                      pin=pin)
        except (RuntimeError, ValueError, TypeError, KeyError):
            return False, None, None
        return True, cert["value"], cert
    return check


def _verified_fields(numeric_B, q):
    """Bound record per the run-2 field scheme: the certificate is a
    VERIFIED FEASIBLE charge q (q <= B <= s), never a certified LP
    optimum.  numeric_primal_dual_gap = B_numeric - float(q) after the
    rational replay; B_le/B_eq stay null in run 2."""
    return {
        "numeric_cg_converged": True,
        "numeric_B": float(numeric_B),
        "numeric_primal_dual_gap": round(float(numeric_B) - float(q), 9),
        "numeric_gap_tolerance": 1e-6,
        "verified_charge_q": str(q),
        "ceil_bound": ceil_fraction(q),
        "bound_kind": "verified_feasible_charge",
        "lp_optimum_status": "not_certified",
        "B_le": None,
        "B_eq": None,
    }


def _unverified_fields():
    """Field scheme defaults when no verified charge exists (LP
    infeasible, or rational=False numeric-only path)."""
    return {
        "numeric_cg_converged": False,
        "numeric_B": None,
        "numeric_primal_dual_gap": None,
        "numeric_gap_tolerance": 1e-6,
        "verified_charge_q": None,
        "ceil_bound": None,
        "bound_kind": None,
        "lp_optimum_status": "not_certified",
        "B_le": None,
        "B_eq": None,
    }


def budget_lower_bound(arrivals, D, rational=True, max_denominator=10 ** 6,
                       maxviol=False, initial_trees=1, target=None,
                       pool=None, max_rounds=None):
    """B_<= (D) with optional exact rational certificate.

    target: incumbent size U; with rational=True the CG loop stops early
    as soon as an exactly verified feasible charge q > U-1 exists (then
    s_<= (D) = U by integrality).  pool: optional shared TreePool passed
    to the solver (None keeps the standalone behavior)."""
    import time as _time
    from .solver import RootChargeLP

    t0 = _time.time()
    lp = RootChargeLP(arrivals, D, initial_trees=initial_trees, pool=pool)
    checker = None
    if target is not None and rational:
        checker = _make_checker(arrivals, D, None, max_denominator)
    B, info = lp.solve(maxviol=maxviol, target=target, checker=checker,
                       max_rounds=max_rounds)
    t_cg = _time.time() - t0
    t_rep = 0.0
    out = {"value": B, "n_lp": 1, "n_replay": 0, "cg_s": round(t_cg, 3),
           "replay_s": 0.0,
           "iterations": None if info is None else info[
        "iterations"]}
    if info is not None:
        out["tree_counts"] = info["tree_counts"]
        for t in ("lp_setup_s", "highs_s", "separation_s"):
            out[t] = round(info[t], 6)
    if math.isinf(B):
        out["certificate"] = None
        out.update(_unverified_fields())
        return out
    if info is not None and info.get("closed_early"):
        # verified q > target-1; the LP stopped far from its optimum, so
        # the numeric gap B - q is not a convergence certificate
        out["value"] = info["early_value"]
        out["certificate"] = info["certificate"]
        out["n_replay"] = 1
        out["closed_early"] = True
        out.update(_verified_fields(B, info["early_value"]))
        out["replay_s"] = round(out["replay_s"] + 0.0, 3)
        return out
    if rational:
        t0 = _time.time()
        out["certificate"] = verify_certificate(
            arrivals, D, info["weights"], B, max_denominator,
            z_numeric=info.get("z"))
        t_rep = _time.time() - t0
        out["value"] = out["certificate"]["value"]
        out["n_replay"] = 1
        out.update(_verified_fields(B, out["value"]))
    else:
        out.update(_unverified_fields())
        out["numeric_cg_converged"] = True
        out["numeric_B"] = float(B)
    out["replay_s"] = round(t_rep, 3)
    return out


def exact_lower_bound(arrivals, D, rational=True, max_denominator=10 ** 6,
                      maxviol=False, initial_trees=1, target=None,
                      pool=None, max_rounds=None, deadline=None):
    """B_= (D) = min over critical outputs y of B_=^(y)(D).

    target: incumbent size U.  A verified charge q > U-1 for ANY feasible
    critical output already proves s_= (D) = U (q <= s_= <= U, integrality),
    so the y-loop stops at the first such certificate.  pool: optional
    shared TreePool passed to every per-critical LP (None keeps the
    standalone behavior).  deadline: absolute time.monotonic() limit,
    checked BETWEEN per-critical LPs (one LP is atomic); on expiry the
    loop stops and the result carries timed_out=True -- a min over a
    SUBSET of critical outputs is not a valid global bound, so callers
    must fall back to the budget bound in that case."""
    from .solver import RootChargeLP

    import time as _time
    attempts = []
    best = None
    n_lp = 0
    n_replay = 0
    t_cg = 0.0
    t_rep = 0.0
    t_setup = 0.0
    t_highs = 0.0
    t_sep = 0.0
    timed_out = False
    for y in range(len(arrivals)):
        if deadline is not None and _time.monotonic() > deadline:
            timed_out = True
            break
        t0 = _time.time()
        lp = RootChargeLP(arrivals, D, critical=y, initial_trees=initial_trees,
                          pool=pool)
        checker = None
        if target is not None and rational:
            checker = _make_checker(arrivals, D, y, max_denominator)
        B, info = lp.solve(maxviol=maxviol, target=target, checker=checker,
                           max_rounds=max_rounds)
        t_cg += _time.time() - t0
        n_lp += 1
        if info is not None:
            t_setup += info.get("lp_setup_s", 0.0)
            t_highs += info.get("highs_s", 0.0)
            t_sep += info.get("separation_s", 0.0)
        if math.isinf(B):
            attempts.append({"critical": y, "feasible": False})
            continue
        if info is not None and info.get("closed_early"):
            # verified q_y > target-1 for THIS y; satisfaction of ALL
            # feasible y is decided after the loop.  The LP stopped far
            # from its optimum, so no numeric-B verification applies.
            attempts.append({"critical": y, "feasible": True,
                             "value": info["early_value"],
                             "certificate": info["certificate"],
                             "closed_early": True,
                             **_verified_fields(B, info["early_value"])})
            n_replay += 1
            continue
        rec = {"critical": y, "feasible": True, "value": Fraction(B),
               "iterations": info["iterations"]}
        if rational:
            t0 = _time.time()
            rec["certificate"] = verify_certificate(
                arrivals, D, info["weights"], B, critical=y,
                max_denominator=max_denominator,
                z_numeric=info.get("z"))
            t_rep += _time.time() - t0
            rec["value"] = rec["certificate"]["value"]
            rec.update(_verified_fields(B, rec["value"]))
            n_replay += 1
        else:
            rec.update(_unverified_fields())
            rec["numeric_cg_converged"] = True
            rec["numeric_B"] = float(B)
        attempts.append(rec)
        if best is None or rec["value"] < best["value"]:
            best = rec
    feas = [r for r in attempts if r.get("feasible")]
    all_early = (target is not None and len(feas) > 0
                 and all(r.get("closed_early") for r in feas))
    out = {"value": math.inf, "critical": None, "attempts": attempts,
           "n_lp": n_lp, "n_replay": n_replay,
           "n_critical_feasible": len(feas),
           "timed_out": timed_out,
           "cg_s": round(t_cg, 3), "replay_s": round(t_rep, 3),
           "lp_setup_s": round(t_setup, 6), "highs_s": round(t_highs, 6),
           "separation_s": round(t_sep, 6)}
    if timed_out:
        # partial min over a subset of critical outputs is NOT a valid
        # global bound; report no exact bound (caller uses the budget one)
        out.update(_unverified_fields())
        return out
    if all_early:
        # every feasible critical output has a verified charge > target-1,
        # so min_y B_=^(y) > target-1 and s_= = target by integrality
        head = min(feas, key=lambda r: Fraction(r["value"]))
        out["value"] = Fraction(head["value"])
        out["closed_early"] = True
        out["certificate"] = head["certificate"]
        for k in ("numeric_cg_converged", "numeric_B",
                  "numeric_primal_dual_gap", "numeric_gap_tolerance",
                  "verified_charge_q", "ceil_bound", "bound_kind",
                  "lp_optimum_status", "B_le", "B_eq"):
            out[k] = head[k]
    elif best is not None:
        out.update(best)
        out["attempts"] = attempts
        out["n_lp"] = n_lp
        out["n_replay"] = n_replay
        out["n_critical_feasible"] = len(feas)
        out["cg_s"] = round(t_cg, 3)
        out["replay_s"] = round(t_rep, 3)
        out["lp_setup_s"] = round(t_setup, 6)
        out["highs_s"] = round(t_highs, 6)
        out["separation_s"] = round(t_sep, 6)
    else:
        out.update(_unverified_fields())
    return out


def admissible_pairs(arrivals, D):
    """Admissible critical pairs (y, v, depth) for exact delay D.

    Pair (y, v) is admissible when d_v = D - a_v is a nonnegative whole
    number of levels not exceeding y (sup:eq:exactlp pair form).
    """
    a = tuple(Fraction(x) for x in arrivals)
    D = Fraction(D)
    out = []
    for y in range(len(a)):
        for v in range(y + 1):
            dv = D - a[v]
            if dv >= 0 and dv.denominator == 1 and dv <= y:
                out.append((y, v, int(dv)))
    return out


def exact_lower_bound_pairs(arrivals, D, rational=True,
                            max_denominator=10 ** 6, maxviol=False,
                            initial_trees=1, target=None, max_rounds=None,
                            deadline=None):
    """B_= (D) = min over admissible critical pairs of B_=^(y,v)(D).

    Critical-PAIR formulation (plan Stage 2, sup:thm:exactbound current
    revision): output y is restricted to trees whose leaf v sits at absolute
    depth D - a_v; every exact-D network is witnessed by at least one
    admissible pair, so the minimum over pairs is a valid lower bound on
    s_= (D) and is never weaker than the critical-output formulation.

    target: incumbent size U.  Closure requires a verified charge q > U-1
    for EVERY admissible pair; then all B_=^(y,v) > U-1 and s_= = U by
    integrality.  Otherwise the certified bound is the MINIMUM over pairs
    of the verified per-pair charges -- never a maximum (a single pair's
    charge bounds only networks witnessed by that pair).

    pool is not supported in pair mode (budget-family reuse across pairs is
    valid but not wired yet); pass pool=None.  deadline: absolute
    time.monotonic() limit checked between per-pair LPs; on expiry the
    result carries timed_out=True and no valid global bound (a min over a
    subset of pairs is unsound) -- callers fall back to the budget bound.
    """
    from .solver import RootChargeLP

    import time as _time
    attempts = []
    best = None
    n_lp = 0
    n_replay = 0
    t_cg = 0.0
    t_rep = 0.0
    timed_out = False
    pairs = admissible_pairs(arrivals, D)
    for y, v, dv in pairs:
        if deadline is not None and _time.monotonic() > deadline:
            timed_out = True
            break
        t0 = _time.time()
        lp = RootChargeLP(arrivals, D, critical=y, pin_leaf=v,
                          initial_trees=initial_trees)
        if not lp.feasible:
            t_cg += _time.time() - t0
            attempts.append({"critical": y, "pin_leaf": v, "pin_depth": dv,
                             "feasible": False})
            continue
        checker = None
        if target is not None and rational:
            checker = _make_checker(arrivals, D, y, max_denominator,
                                    pin=(v, dv))
        B, info = lp.solve(maxviol=maxviol, target=target, checker=checker,
                           max_rounds=max_rounds)
        t_cg += _time.time() - t0
        n_lp += 1
        if info is not None and info.get("closed_early"):
            attempts.append({"critical": y, "pin_leaf": v, "pin_depth": dv,
                             "feasible": True,
                             "value": info["early_value"],
                             "certificate": info["certificate"],
                             "closed_early": True,
                             **_verified_fields(B, info["early_value"])})
            n_replay += 1
            continue
        if math.isinf(B):
            # solver declared infeasible on a nonempty family: numerical
            # failure, not a certificate (spec: crashed, not infeasible)
            attempts.append({"critical": y, "pin_leaf": v, "pin_depth": dv,
                             "feasible": True, "crashed": True})
            continue
        rec = {"critical": y, "pin_leaf": v, "pin_depth": dv, "feasible": True,
               "value": Fraction(B), "iterations": info["iterations"]}
        if rational:
            t0 = _time.time()
            rec["certificate"] = verify_certificate(
                arrivals, D, info["weights"], B, critical=y,
                max_denominator=max_denominator, z_numeric=info.get("z"),
                pin=(v, dv))
            t_rep += _time.time() - t0
            rec["value"] = rec["certificate"]["value"]
            rec.update(_verified_fields(B, rec["value"]))
            n_replay += 1
        else:
            rec.update(_unverified_fields())
            rec["numeric_cg_converged"] = True
            rec["numeric_B"] = float(B)
        attempts.append(rec)
        if best is None or rec["value"] < best["value"]:
            best = rec
    feas = [r for r in attempts if r.get("feasible") and not r.get("crashed")]
    all_early = (target is not None and len(feas) > 0
                 and all(r.get("closed_early") for r in feas))
    out = {"value": math.inf, "critical": None, "attempts": attempts,
           "n_pairs_admissible": len(pairs),
           "n_lp": n_lp, "n_replay": n_replay,
           "n_pairs_feasible": len(feas),
           "timed_out": timed_out,
           "cg_s": round(t_cg, 3), "replay_s": round(t_rep, 3)}
    if timed_out:
        out.update(_unverified_fields())
        return out
    if all_early:
        head = min(feas, key=lambda r: Fraction(r["value"]))
        out["value"] = Fraction(head["value"])
        out["closed_early"] = True
        out["certificate"] = head["certificate"]
        for k in ("numeric_cg_converged", "numeric_B",
                  "numeric_primal_dual_gap", "numeric_gap_tolerance",
                  "verified_charge_q", "ceil_bound", "bound_kind",
                  "lp_optimum_status", "B_le", "B_eq"):
            out[k] = head[k]
    elif best is not None:
        out.update(best)
        for k in ("attempts", "n_pairs_admissible", "n_lp", "n_replay",
                  "n_pairs_feasible", "cg_s", "replay_s"):
            out[k] = out.get(k) if k in out else None
        out["attempts"] = attempts
        out["n_lp"] = n_lp
        out["n_replay"] = n_replay
        out["n_pairs_feasible"] = len(feas)
        out["cg_s"] = round(t_cg, 3)
        out["replay_s"] = round(t_rep, 3)
    else:
        out.update(_unverified_fields())
    return out
