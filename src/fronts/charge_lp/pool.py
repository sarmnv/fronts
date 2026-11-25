"""Shared pool of tree constraints across LP queries on one profile.

A tree constraint (x, mask) is valid for a query (D, critical) iff the
tree's exact root level is <= D (any output, budget queries and
non-critical outputs of exact queries) or == D (the critical output of an
exact query).  The root level depends only on the arrival profile, not on
the query, so trees separated for one budget can be reused for any other
budget on the same profile.  Levels are stored as exact Fractions.
"""
from __future__ import annotations

import json
import os
from fractions import Fraction


def mask_intervals(mask, intervals):
    """Decode an interval bitmask into the set of (u, v) cells."""
    out = set()
    m, k = mask, 0
    while m:
        if m & 1:
            out.add(intervals[k])
        m >>= 1
        k += 1
    return out


def mask_root_level(mask, intervals, n, arrivals):
    """Exact root level (Fraction) of the tree encoded by the mask.

    The binary tree over its internal-cell set is reconstructed uniquely:
    the split of (u, v) is z such that (u, z-1) and (z, v) are the direct
    children -- the maximal mask cells starting at u / ending at v inside
    (u, v), or leaves (u, u) / (v, v).  Levels are exact: leaf (u, u) has
    level a[u]; an internal node is one edge above the deeper child.
    Raises ValueError if the mask is not a consistent tree.
    """
    a = [Fraction(v) for v in arrivals]
    cells = mask_intervals(mask, intervals)
    by_start = {}
    by_end = {}
    for (u, v) in cells:
        by_start.setdefault(u, []).append(v)
        by_end.setdefault(v, []).append(u)

    def split(u, v):
        lw = [w for w in by_start.get(u, ()) if w < v]
        lj = max(lw) if lw else u
        rw = [w for w in by_end.get(v, ()) if w > u]
        ri = min(rw) if rw else v
        if lj + 1 != ri:
            raise ValueError(
                f"mask is not a tree on [0, {v}]: children "
                f"({u},{lj}) and ({ri},{v}) are not adjacent")
        return lj, ri

    def level(u, v):
        if u == v:
            return a[u]
        lj, ri = split(u, v)
        return 1 + max(level(u, lj), level(ri, v))

    if not cells:
        return a[0]
    x = max(v for (_, v) in cells)
    return level(0, x)


class TreePool:
    """Per-profile pool of generated tree constraints: {x: {mask: level}}."""

    def __init__(self):
        self.trees: dict[int, dict[int, Fraction]] = {}

    def add(self, x, mask, level):
        self.trees.setdefault(x, {})[mask] = Fraction(level)

    def filter(self, n, D, critical=None):
        """All pooled (x, mask) valid for the query (D, critical).

        Non-critical outputs admit root level <= D; the critical output
        requires exactly D.  Masks that do not fit width n are skipped.
        """
        D = Fraction(D)
        nbits = n * (n - 1) // 2
        out = []
        for x in sorted(self.trees):
            if x >= n:
                continue
            for mask in sorted(self.trees[x]):
                if mask.bit_length() > nbits:
                    continue
                lvl = self.trees[x][mask]
                if x == critical:
                    if lvl == D:
                        out.append((x, mask))
                elif lvl <= D:
                    out.append((x, mask))
        return out

    def size(self):
        return sum(len(d) for d in self.trees.values())

    def to_data(self):
        """Plain-dict form (ints/strs) for pickling or JSON."""
        return {str(x): {str(m): str(l) for m, l in sorted(d.items())}
                for x, d in sorted(self.trees.items())}

    def update_from_data(self, data):
        """Merge another pool's entries (safe superset union)."""
        for x_s, entries in (data or {}).items():
            x = int(x_s)
            slot = self.trees.setdefault(x, {})
            for m_s, lvl in entries.items():
                slot[int(m_s)] = Fraction(lvl)

    @classmethod
    def from_data(cls, data):
        pool = cls()
        if data:
            pool.trees = {int(x): {int(m): Fraction(l) for m, l in d.items()}
                          for x, d in data.items()}
        return pool

    def save(self, path):
        tmp = f"{path}.tmp"
        with open(tmp, "w") as f:
            json.dump(self.to_data(), f)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        if not os.path.exists(path):
            return cls()
        with open(path) as f:
            return cls.from_data(json.load(f))
