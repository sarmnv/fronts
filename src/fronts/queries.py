"""Certified front queries (TODO item 5).

Thin re-exports of the certified pipeline:

- ``certified_point``        -- exact s_= (D): verified LP lower bound +
  replayed witness; complete finite fallback closes the gap
  (status "certified_without_search" / "exact_fallback" / "open");
- ``certified_budget_point`` -- budget s_<= (D), same discipline;
- ``exact_front``            -- full exact-delay front over the certified
  spectrum, with budget prefix minima;
- ``budget_pareto_front``    -- output-sensitive Pareto front by recursive
  bisection over candidate delays;
- ``budget_pareto_front_zone`` -- same, but equality-zone points are
  answered by the zonal formula ceil(f - D) with replayed witnesses;
- ``certified_point_dmin``   -- one budget solve certifies D = d_min;
- ``exact_tail_front``       -- strict tail via the tree DP
  (2N - 2 - max d_T(0)), applicable strictly for D > D_ripple.
"""
from __future__ import annotations

from .charge_lp.exact_front import (
    certified_budget_point,
    certified_point,
    exact_front,
)
from .charge_lp.pareto_bisect import budget_pareto_front
from .charge_lp.zone_front import (
    budget_pareto_front_zone,
    certified_point_dmin,
    zone_for,
)
from .tail_exact import exact_tail_front

__all__ = [
    "certified_point",
    "certified_budget_point",
    "certified_point_dmin",
    "exact_front",
    "budget_pareto_front",
    "budget_pareto_front_zone",
    "zone_for",
    "exact_tail_front",
]
