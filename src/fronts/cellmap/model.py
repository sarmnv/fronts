"""CellMap model: row-bitmask representation, validity, exact levels.

Representation: a network of width N is a list ``rows`` of N ints.
Bit y of ``rows[x]`` is set iff cell (x, y) is active: output x consumes
prefix [0, y] (the top combination of the tree node on interval [y, x]).
Every row contains its diagonal bit x and its bit 0.

Cell (x, y) with next source z (the smallest source > y in row x) combines
L(x, z) with L(z-1, y), so it needs the companion cell (z-1, y); a cell
with z-1 == y needs no companion. Validity, size, and levels follow the
definitions of the paper (Sec. II). All arithmetic is exact: arrivals are
Fractions.
"""
from __future__ import annotations

import json
from fractions import Fraction


def F(value) -> Fraction:
    return value if isinstance(value, Fraction) else Fraction(str(value))


def ceil_fraction(x: Fraction) -> int:
    return -((-x.numerator) // x.denominator)


def parse_profile(text_or_seq) -> tuple[Fraction, ...]:
    if isinstance(text_or_seq, str):
        return tuple(
            F(part.strip()) for part in text_or_seq.split(",") if part.strip()
        )
    return tuple(F(x) for x in text_or_seq)


def parse_rows(rows, n: int | None = None) -> list[int]:
    out = [int(r, 16) if isinstance(r, str) else int(r) for r in rows]
    if n is not None and len(out) != n:
        raise ValueError(f"row count {len(out)} != N={n}")
    return out


def valid_row(rows, x: int, row: int) -> bool:
    """Companion-cell validity of row x against rows[0..x-1]."""
    if not (row & 1) or not (row & (1 << x)):
        return False
    for y in range(x - 1, 0, -1):
        if not ((row >> y) & 1):
            continue
        z = min(z for z in range(y + 1, x + 1) if (row >> z) & 1)
        if z - 1 > y and not ((rows[z - 1] >> y) & 1):
            return False
    return True


def check_validity(rows, n: int) -> tuple[bool, str]:
    for x in range(n):
        if not (rows[x] >> x) & 1:
            return False, f"diagonal cell ({x},{x}) inactive"
        if not rows[x] & 1:
            return False, f"cell ({x},0) inactive"
    for x in range(1, n):
        if not valid_row(rows, x, rows[x]):
            return False, f"companion violation in row {x}"
    return True, "ok"


def evaluate_rows(rows, arrivals):
    """Exact recomputation. Returns (cost, output_levels, levels).

    levels[x] maps source y -> L(x, y) for the active sources of row x.
    Raises ValueError on an invalid row.
    """
    a = tuple(F(x) for x in arrivals)
    n = len(a)
    if len(rows) != n:
        raise ValueError("wrong number of rows")
    levels: list[dict[int, Fraction]] = []
    for x, row in enumerate(rows):
        if not valid_row(rows, x, row):
            raise ValueError(f"invalid row {x}: {row}")
        sources = [y for y in range(x + 1) if (row >> y) & 1]
        current = {x: a[x]}
        for k in range(len(sources) - 2, -1, -1):
            y, ell = sources[k], sources[k + 1]
            current[y] = 1 + max(current[ell], levels[ell - 1][y])
        levels.append(current)
    cost = sum(row.bit_count() - 1 for row in rows)
    output_levels = [levels[x][0] for x in range(n)]
    return cost, output_levels, levels


def network_delay(rows, arrivals) -> Fraction:
    _, outputs, _ = evaluate_rows(rows, arrivals)
    return max(outputs)


# ---------- tree (interval set) <-> rows conversion ----------

def tree_to_rows(n: int, trees: list[set[tuple[int, int]]]) -> list[int]:
    """Build a network from output trees given as sets of cells (u, v)."""
    rows = [(1 << x) | 1 for x in range(n)]
    for x, tree in enumerate(trees):
        if x == 0:
            continue
        for (u, v) in tree:
            rows[v] |= 1 << u
    return legalize(rows)


def legalize(rows: list[int]) -> list[int]:
    """Add companion cells until every cell's companion exists."""
    rows = list(rows)
    n = len(rows)
    changed = True
    while changed:
        changed = False
        for x in range(n - 1, 0, -1):
            srcs = [y for y in range(x + 1) if (rows[x] >> y) & 1]
            for i in range(len(srcs) - 1):
                y, z = srcs[i], srcs[i + 1]
                if z - 1 > y and not (rows[z - 1] >> y) & 1:
                    rows[z - 1] |= 1 << y
                    changed = True
    return rows


def rows_to_json(rows) -> str:
    return json.dumps([hex(r) for r in rows])


def rows_from_json(text: str) -> list[int]:
    return parse_rows(json.loads(text))
