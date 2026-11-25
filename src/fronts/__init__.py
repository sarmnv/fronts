"""Exact and budget size-delay fronts of parallel prefix circuits with
real arrival times.

Facade over the certified pipeline (see README):

    from fronts import (
        # thresholds (TODO 1)
        d_min, d_max, e_min, d_ripple, snir_f, c_max, d_eq,
        equality_zone,
        # spectrum and zone markup (TODO 2-3)
        achievable_delays, classify, witness, ZoneMap,
        # certified queries and fronts (TODO 5)
        certified_point, certified_budget_point, certified_point_dmin,
        exact_front, budget_pareto_front, budget_pareto_front_zone,
        exact_tail_front,
    )

All proof-carrying values use exact rational arithmetic (Fraction).
LP lower bounds are numerically solved (HiGHS) and then verified by
independent rational replay; a timeout or an open point is never
reported as infeasibility.
"""
from .build import (
    Front,
    FrontPoint,
    build_budget_front,
    build_exact_front,
    equality_front,
    refine_front,
    tail_front,
)
from .cellmap.model import F, evaluate_rows, network_delay, parse_profile
from .classify import ZoneMap, achievable_delays, classify, witness
from .constructors import brent_kung, kogge_stone, network, ripple, sklansky
from .plot import plot_front
from .queries import (
    budget_pareto_front,
    budget_pareto_front_zone,
    certified_budget_point,
    certified_point,
    certified_point_dmin,
    exact_front,
    exact_tail_front,
    zone_for,
)
from .thresholds import (
    c_max,
    d_eq,
    d_max,
    d_min,
    d_ripple,
    e_min,
    equality_zone,
    snir_f,
)

from .store import FrontStore, is_integer_profile

__version__ = "0.1.0"

__all__ = [
    # profile / evaluation primitives
    "F", "parse_profile", "evaluate_rows", "network_delay",
    # thresholds
    "d_min", "d_max", "e_min", "d_ripple", "snir_f", "c_max", "d_eq",
    "equality_zone",
    # spectrum and zones
    "achievable_delays", "classify", "witness", "ZoneMap",
    # certified queries and fronts
    "certified_point", "certified_budget_point", "certified_point_dmin",
    "exact_front", "budget_pareto_front", "budget_pareto_front_zone",
    "exact_tail_front", "zone_for",
    # special cases and full-front assembly (TODO 5-6)
    "equality_front", "tail_front", "refine_front",
    "build_exact_front", "build_budget_front", "Front", "FrontPoint",
    # front database and plotting
    "FrontStore", "is_integer_profile", "plot_front",
    # classic constructors
    "ripple", "brent_kung", "sklansky", "kogge_stone", "network",
]
