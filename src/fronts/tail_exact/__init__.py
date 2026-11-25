"""Exact strict-tail front (formula 2N-2-max d_T(0), tree DP).

Применимость: СТРОГО D > D_ripple(a). Реализация: `tail_dp`.
"""
from .tail_dp import (
    exact_tail_front,
    max_d0_for_delay,
    ripple_delay,
    size_for_delay,
)

__all__ = [
    "exact_tail_front",
    "max_d0_for_delay",
    "ripple_delay",
    "size_for_delay",
]
