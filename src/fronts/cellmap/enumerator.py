"""Exhaustive enumeration of all valid networks of width n.

Row-by-row DFS in lexicographic order; intended for small N and for
differential audits of the fallback search and the spectrum DP.
"""
from __future__ import annotations

from .model import valid_row


def all_networks(n: int) -> list[tuple[int, ...]]:
    rows = [0] * n
    out: list[tuple[int, ...]] = []

    def dfs(x: int) -> None:
        if x == n:
            out.append(tuple(rows))
            return
        mandatory = 1 | (1 << x)
        for opt in range(1 << max(0, x - 1)):
            row = mandatory | (opt << 1)
            if not valid_row(rows, x, row):
                continue
            rows[x] = row
            dfs(x + 1)
        rows[x] = 0

    dfs(0)
    return out
