"""Cheap combinatorial charges: rigorous LP-free lower bounds.

Any charge assignment with nonnegative weights and cell capacities
sum_x w_{x,I} <= 1 is feasible for the Charge-LP, so

    q = sum_x min_{T in T_x(D)} w_x(T)  <=  B_{<=}(D)  <=  s_{<=}(D).

Each scheme below guarantees capacity by construction; z_x is evaluated with
the exact weighted-tree DP (``exact_weighted_min``), so the returned q is a
verified rational feasible charge -- no LP solver involved.  If q > U - 1 for
a replayed incumbent U, the point is closed by certificate without any LP.

Schemes (weights for x >= v(I), zero otherwise):
  consumer  -- w_{x,I} = 1/(N - v(I)): capacity binds with equality.
  uniform   -- w_{x,I} = 1/N: capacity (N-v)/N <= 1.
  span      -- w_{x,I} = 1/((v-u+1)(N - v(I))): short cells get less total
               budget, favouring trees that use wide cells early.

This is the prefilter from docs/lp_acceleration_plan.md (idea 1.6).
"""
from __future__ import annotations

from fractions import Fraction

from .separation import exact_weighted_min

SCHEMES = ("consumer", "uniform", "span")


def cheap_charge(arrivals, D, scheme="consumer"):
    """Verified feasible rational charge.  Returns (q, z, errors).

    q is a Fraction lower bound on B_{<=}(D); errors is a list of exact
    verification failures (empty = rigorous).
    """
    a = tuple(Fraction(x) for x in arrivals)
    n = len(a)
    D = Fraction(D)
    z = {}
    errors = []
    for x in range(n):
        weights = {}
        for v in range(1, x + 1):
            for u in range(v):
                if scheme == "consumer":
                    w = Fraction(1, n - v)
                elif scheme == "uniform":
                    w = Fraction(1, n)
                elif scheme == "span":
                    w = Fraction(1, (v - u + 1) * (n - v))
                else:
                    raise ValueError(f"unknown scheme {scheme!r}")
                weights[(x, (u, v))] = w
        cost, _tree = exact_weighted_min(arrivals, D, x, weights)
        if cost is None:
            z[x] = Fraction(0)
        else:
            z[x] = cost
    q = sum(z.values(), Fraction(0))
    # exact verification of capacity/nonnegativity (by construction) and of
    # the tree constraints (exact_weighted_min IS the exact minimum, so
    # z_x <= w_x(T) for every T by definition); re-check capacities anyway.
    for v in range(1, n):
        for u in range(v):
            s = Fraction(0)
            for x in range(v, n):
                if scheme == "consumer":
                    w = Fraction(1, n - v)
                elif scheme == "uniform":
                    w = Fraction(1, n)
                else:
                    w = Fraction(1, (v - u + 1) * (n - v))
                s += w
            if s > 1:
                errors.append(f"capacity violated for cell ({u},{v}): {s}")
            if w < 0:
                errors.append(f"negative weight for cell ({u},{v})")
    return q, z, errors


def best_cheap_bound(arrivals, D, schemes=SCHEMES):
    """Try every scheme, return the strongest verified (q, scheme, errors)."""
    best = (Fraction(0), None, ["no scheme ran"])
    for scheme in schemes:
        q, _z, errors = cheap_charge(arrivals, D, scheme)
        if not errors and (best[1] is None or q > best[0]):
            best = (q, scheme, errors)
    return best
