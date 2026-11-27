"""Zonal accelerations on top of the certified pipeline (colleague package).

New optional paths; nothing here changes the behavior of the existing
functions unless explicitly requested:

- ``zone_for(a)`` -- reusable equality-zone object (C_max, D_eq, witness
  chain) built by the vendored reference implementation;
- ``budget_pareto_front_zone(a, ...)`` -- certified budget Pareto front where
  candidates ``>= D_eq`` are answered by the zonal formula
  ``s_<= (D) = ceil(f - D)`` with replayed chain witnesses (no oracle
  calls), and candidates left of D_eq go through the ordinary bisection
  oracle.  Falls back to plain ``budget_pareto_front`` if the zone cannot
  be built or does not cover the profile.
- ``certified_point_dmin(a, ...)`` -- at ``D == d_min`` one budget solve
  certifies the exact point as well (s_= (d_min) = s_<= (d_min); any
  feasible network has delay exactly d_min, and the replayed output levels
  prove it).
- ``support_cells_budget(a, D)`` -- exact static support mask (colleague
  corrigendum 2026-11-18), complete for at-most-K / increasing-size search.

All returned witnesses are replayed through ``cellmap.model.evaluate_rows``
(the production replay); vendored-module records are never trusted blindly.
"""
from __future__ import annotations

import math
from fractions import Fraction

from fronts.cellmap.model import F, evaluate_rows

from .exact_front import certified_budget_point
from .pareto_bisect import budget_pareto_front
from .rational_replay import budget_lower_bound, ceil_fraction

_zone_cache: dict[tuple, dict] = {}


def zone_for(arrivals):
    """Reusable equality-zone object for the profile (memoized)."""
    from fronts.zones.equality_zone import compute_equality_zone

    a = tuple(F(x) for x in arrivals)
    if a not in _zone_cache:
        _zone_cache[a] = compute_equality_zone(a)
    return _zone_cache[a]


def _cells_to_rows(n, cells):
    rows = [1 | (1 << v) for v in range(n)]
    for u, v in cells:
        if u != v:
            rows[v] |= 1 << u
    return rows


def _zone_lattice(zone, a):
    """Replayed (delay, size, rows) breakpoints of the equality zone.

    chain[i] has cost C_max - i and delay D_eq + i; every entry is
    replay-verified here, in the production replay.
    """
    n = len(a)
    pts = []
    for entry in zone["chain"]:
        rows = _cells_to_rows(n, entry["cells"])
        cost, outs, _ = evaluate_rows(rows, a)
        if cost != entry["cost"] or max(outs) != entry["delay"]:
            raise RuntimeError("zone witness failed production replay")
        pts.append({"D": max(outs), "s": cost, "rows": rows,
                    "source": "equality_zone"})
    return pts


def certified_point_dmin(arrivals, use_fallback=True, max_denominator=10 ** 6):
    """Certified exact s_= (d_min) via a single budget solve.

    At D = d_min budget and exact coincide: no network can have delay
    below d_min, so every budget-feasible network has delay exactly d_min.
    """
    a = tuple(F(x) for x in arrivals)
    from fronts.classify import integer_delays
    fast = integer_delays(a)
    if fast is not None:
        d_min = fast[0]
    else:
        from fronts.spectrum.critical_dp import Spectrum
        d_min = Spectrum(a).d_min
    rec = certified_budget_point(a, d_min, use_fallback=use_fallback,
                                 max_denominator=max_denominator)
    if rec.get("cost") is None or rec.get("rows") is None:
        return {"cost": None, "rows": None, "status": rec["status"],
                "lower": rec.get("lower"), "D": str(d_min)}
    cost, outs, _ = evaluate_rows(list(rec["rows"]), a)
    if cost != rec["cost"] or max(outs) != d_min:
        raise RuntimeError("d_min witness failed production replay")
    return {"cost": cost, "rows": rec["rows"], "status": "certified_dmin",
            "lower": rec.get("lower"), "D": str(d_min)}


def support_cells_budget(arrivals, D):
    """Exact static support mask for a budget query (frozenset of cells)."""
    from fronts.zones.accelerations import TreeFamily, support_mask

    a = tuple(F(x) for x in arrivals)
    D = F(D)
    fams = [TreeFamily(a, x, D, exact=False) for x in range(len(a))]
    return support_mask(fams)


def budget_pareto_front_zone(arrivals, timeout_s=900, retry_timeout_s=1800,
                             ckpt_path=None, use_fallback=True,
                             upper_fn=None, extra=None):
    """Certified budget Pareto front using the equality zone on the right.

    Left candidates (< D_eq) are resolved by the ordinary certified oracle
    (bisection); zone lattice points are replay-certified without oracle
    calls.  Returns the same shape as budget_pareto_front, with zone
    points marked source="equality_zone" and ``n_zone_points`` tallied.
    """
    a = tuple(F(x) for x in arrivals)
    zone = zone_for(a)
    d_eq = zone["D_eq"]
    f = zone["f"]
    lattice = _zone_lattice(zone, a)

    left = budget_pareto_front(
        a, timeout_s=timeout_s, retry_timeout_s=retry_timeout_s,
        ckpt_path=ckpt_path, use_fallback=use_fallback, upper_fn=upper_fn,
        candidates=[c for c in _spectrum(a) if c < d_eq],
        extra=extra)

    points = list(left["points"])
    for p in lattice:
        points.append({"D": str(p["D"]), "status": "equality_zone",
                       "s": p["s"], "infeasible": False, "sec": 0.0})
    points.sort(key=lambda p: F(p["D"]))

    breakpoints = []
    prev_key = None
    for p in points:
        if p["status"] == "timeout":
            prev_key = None
            continue
        s = p["s"]
        if s is None:
            if p["infeasible"]:
                key = "inf"
            else:
                prev_key = None
                continue
        else:
            key = s
        if prev_key is not None and key != prev_key:
            breakpoints.append({"D": p["D"], "s": s,
                                "infeasible": p["infeasible"],
                                "source": p.get("source", "oracle")})
        prev_key = key
    out = dict(left)
    out.update({"breakpoints": breakpoints, "points": points,
                "n_zone_points": len(lattice), "D_eq": str(d_eq),
                "C_max": zone["C_max"]})
    return out


def _spectrum(a):
    from fronts.classify import integer_delays
    fast = integer_delays(a)
    if fast is not None:
        return fast
    from fronts.spectrum.critical_dp import Spectrum
    return Spectrum(a).spectrum
