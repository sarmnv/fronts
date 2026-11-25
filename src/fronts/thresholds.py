"""Thresholds of the zonal structure (TODO item 1).

For a profile ``a`` of width ``N``:

- ``d_min``    -- minimum achievable network delay (interval DP);
- ``d_max``    -- maximum achievable network delay, ``N - 1 + max(a)``;
- ``e_min``    -- profile excess, ``max(a_0, max_v (a_v - v + 1))``;
- ``d_ripple`` -- cascade (ripple) delay, ``N - 1 + e_min``;
- ``snir_f``   -- generalized Snir bound ``f(a) = 2N - 2 + e_min``;
- ``c_max``    -- maximum size of an equality-class network;
- ``d_eq``     -- left boundary of the equality zone, ``f(a) - c_max``.

``c_max``/``d_eq`` accept ``method="direct"`` (memoized spectral
recursion, default) or ``method="pushdown"`` (polynomial worst case for
arbitrary spread; run only when explicitly requested).
"""
from __future__ import annotations

from fractions import Fraction

from .cellmap.model import F
from .zones import accelerations as _acc


def _profile(a) -> tuple[Fraction, ...]:
    return tuple(F(x) for x in a)


def d_min(a) -> Fraction:
    """Minimum achievable delay: min root level of a full-output tree."""
    return _acc.minimum_delay(_profile(a))


def d_max(a) -> Fraction:
    """Maximum achievable delay: (N - 1) + max(a)."""
    p = _profile(a)
    return (len(p) - 1) + max(p)


def e_min(a) -> Fraction:
    """Profile excess: max(a_0, max_{v>=1} (a_v - v + 1))."""
    return _acc.snir_parameters(_profile(a))["e_min"]


def d_ripple(a) -> Fraction:
    """Cascade delay: N - 1 + e_min(a)."""
    return _acc.ripple_delay(_profile(a))


def snir_f(a) -> Fraction:
    """Generalized Snir bound f(a) = 2N - 2 + e_min(a)."""
    return _acc.snir_parameters(_profile(a))["f"]


def equality_zone(a, with_witnesses: bool = True, method: str = "direct"):
    """Full equality-zone object: C_max, D_eq, f, D_ripple, witness chain.

    method="direct"   -- memoized spectral recursion (default);
    method="pushdown" -- pushdown summaries, polynomial in N for any
                         spread (no witness chain; explicit opt-in only).
    """
    p = _profile(a)
    if method == "direct":
        from .zones.equality_zone import compute_equality_zone

        return compute_equality_zone(p, with_witnesses=with_witnesses)
    if method == "pushdown":
        from .zones.pushdown_zone import equality_boundary

        d_eq, c_max, stats = equality_boundary(p)
        return {"D_eq": d_eq, "C_max": c_max,
                "f": _acc.snir_parameters(p)["f"],
                "D_ripple": _acc.ripple_delay(p),
                "chain": [], "stats": stats,
                "complete_zone": False}
    raise ValueError(f"unknown equality-zone method: {method!r}")


def c_max(a, method: str = "direct") -> int:
    """Maximum size of an equality-class network."""
    return equality_zone(a, with_witnesses=False, method=method)["C_max"]


def d_eq(a, method: str = "direct") -> Fraction:
    """Left boundary of the equality zone: f(a) - C_max(a)."""
    return equality_zone(a, with_witnesses=False, method=method)["D_eq"]
