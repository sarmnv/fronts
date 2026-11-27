"""Certified fast rules and search primitives for real-arrival CellMaps.

Conventions
-----------
A cell is a pair (lo, hi), 0 <= lo < hi < N.  Diagonal cells are implicit.
Output roots (0, x), x=1,...,N-1, are mandatory.  All public candidates are
accepted only through exact rational replay.

This module is a reference implementation of the rules in
``Техническая_записка_DP-guided_fallback_N16.md``.  It does not replace the
complete row/tree fallback: an unresolved result must be handed to that
fallback.  Exact static support is complete also for isolated exactly-K
search: in a valid network every cell (u,v) belongs to its own output tree
T_v(M).  For the same reason the union of all actual output trees is the
whole valid CellMap; see the corrigendum in the technical note.

The zonal formulas follow the supplied zonal draft.  This module can extend an
already replayed zero-defect witness to an equality suffix.  The companion
module ``cellmap_equality_zone.py`` additionally computes C_max and D_eq by
direct memoized spectral membership and recovers fully replayed witnesses; no
pushdown polynomial-time claim is attached to that direct implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
from math import inf
from typing import Callable, Iterable, Iterator, Optional


def F(value) -> Fraction:
    """Convert input to exact rational arithmetic without binary float noise."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, float):
        return Fraction(str(value))
    return Fraction(value)


def ceil_fraction(x) -> int:
    x = F(x)
    return -((-x.numerator) // x.denominator)


def floor_fraction(x) -> int:
    x = F(x)
    return x.numerator // x.denominator


def _profile(arrivals) -> tuple[Fraction, ...]:
    a = tuple(F(x) for x in arrivals)
    if not a:
        raise ValueError("Empty arrival profile")
    if any(x < 0 for x in a):
        raise ValueError("Arrival times must be nonnegative")
    return a


# ---------------------------------------------------------------------------
# Independent CellMap replay and output trees
# ---------------------------------------------------------------------------


def rows_from_cells(n: int, cells: Iterable[tuple[int, int]]) -> tuple[int, ...]:
    rows = [1 | (1 << x) for x in range(n)]
    for lo, hi in cells:
        if not (0 <= lo < hi < n):
            raise ValueError(f"Invalid cell {(lo, hi)}")
        rows[hi] |= 1 << lo
    return tuple(rows)


def cells_from_rows(rows) -> frozenset[tuple[int, int]]:
    return frozenset(
        (lo, hi)
        for hi, row in enumerate(rows)
        for lo in range(hi)
        if (row >> lo) & 1
    )


def valid_row(rows, x: int, row: int) -> bool:
    if not (row & 1) or not (row & (1 << x)):
        return False
    pending = (row >> 1) & ((1 << max(x - 1, 0)) - 1)
    sources = []
    while pending:
        bit = pending & -pending
        sources.append(bit.bit_length())
        pending ^= bit
    nxt = x
    for lo in reversed(sources):
        hi = nxt - 1
        if hi > lo and not ((rows[hi] >> lo) & 1):
            return False
        nxt = lo
    return True


def evaluate_rows(rows, arrivals, *, raw: bool = False, _integer_values=None):
    """Exact independent replay: return size, output levels, all row levels."""
    if _integer_values is not None:
        values = _integer_values
        integer_levels = True
    else:
        a = _profile(arrivals)
        integer_levels = all(x.denominator == 1 for x in a)
        values = tuple(int(x) for x in a) if integer_levels else a
    n = len(values)
    if len(rows) != n:
        raise ValueError("Wrong number of CellMap rows")
    levels = []
    for x, row in enumerate(rows):
        if not valid_row(rows, x, row):
            raise ValueError(f"Invalid CellMap row {x}: {row}")
        sources = [y for y in range(x + 1) if (row >> y) & 1]
        current = {x: values[x]}
        for k in range(len(sources) - 2, -1, -1):
            lo, nxt = sources[k], sources[k + 1]
            current[lo] = 1 + max(current[nxt], levels[nxt - 1][lo])
        levels.append(current)
    cost = sum(row.bit_count() - 1 for row in rows)
    if integer_levels and not raw:
        levels = [{k: Fraction(v) for k, v in row.items()} for row in levels]
    outputs = [levels[x][0] for x in range(n)]
    return cost, outputs, levels


def replay_candidate(arrivals, candidate, D=None, exact: bool = False,
                     source: Optional[str] = None, *, include_cells: bool = True,
                     include_levels: bool = False, raw: bool = False,
                     _integer_values=None):
    """Replay rows/cells/a witness dict and return a normalized witness.

    Arbitrary tree unions enter here only as candidates.  A returned witness
    always contains the cells and output levels actually obtained by replay.
    """
    declared_cost = None
    if isinstance(candidate, dict):
        source = source or candidate.get("source", "external")
        declared_cost = candidate.get("cost")
        if "rows" in candidate:
            rows = tuple(candidate["rows"])
        elif "cells" in candidate:
            rows = rows_from_cells(len(arrivals), candidate["cells"])
        else:
            raise ValueError("Witness dict needs rows or cells")
    elif isinstance(candidate, (tuple, list)) and len(candidate) == 2 \
            and isinstance(candidate[0], int):
        declared_cost, rows = candidate
        rows = tuple(rows)
        source = source or "external"
    else:
        rows = rows_from_cells(len(arrivals), candidate)
        source = source or "candidate_cells"
    cost, outputs, levels = evaluate_rows(
        rows, arrivals, raw=raw, _integer_values=_integer_values)
    cells = cells_from_rows(rows) if include_cells else None
    if declared_cost is not None and declared_cost != cost:
        raise ValueError("Declared size disagrees with replay")
    delay = max(outputs)
    if D is not None:
        target = F(D)
        if delay > target or (exact and delay != target):
            raise ValueError("Candidate does not satisfy the delay query")
    witness = {
        "cost": cost,
        "size": cost,
        "rows": rows,
        "cells": cells,
        "outputs": outputs,
        "delay": delay,
        "source": source or "external",
    }
    if include_levels:
        witness["levels"] = levels
    return witness


def tree_leaves(tree) -> tuple[int, ...]:
    if isinstance(tree, int):
        return (tree,)
    return tree_leaves(tree[0]) + tree_leaves(tree[1])


def tree_cells(tree) -> frozenset[tuple[int, int]]:
    if isinstance(tree, int):
        return frozenset()
    leaves = tree_leaves(tree)
    return (frozenset({(leaves[0], leaves[-1])})
            | tree_cells(tree[0]) | tree_cells(tree[1]))


def tree_delay(tree, arrivals) -> Fraction:
    a = _profile(arrivals)
    if isinstance(tree, int):
        return a[tree]
    return 1 + max(tree_delay(tree[0], a), tree_delay(tree[1], a))


def tree_depths(tree, depth: int = 0) -> dict[int, int]:
    if isinstance(tree, int):
        return {tree: depth}
    answer = tree_depths(tree[0], depth + 1)
    answer.update(tree_depths(tree[1], depth + 1))
    return answer


def output_tree(rows, x: int):
    def rec(lo: int, hi: int):
        if lo == hi:
            return lo
        sources = [y for y in range(lo, hi + 1) if (rows[hi] >> y) & 1]
        if len(sources) < 2 or sources[0] != lo or sources[-1] != hi:
            raise ValueError(f"Cannot recover output interval {(lo, hi)}")
        split = sources[1]
        return rec(lo, split - 1), rec(split, hi)
    return rec(0, x)


def output_tree_cells(rows) -> frozenset[tuple[int, int]]:
    return frozenset().union(*(
        tree_cells(output_tree(rows, x)) for x in range(1, len(rows))
    )) if len(rows) > 1 else frozenset()


def output_kernel(arrivals, candidate):
    """Replay the union of actual output trees (identity for valid CellMaps).

    The identity assertion is intentional: every cell (u,v) occurs in T_v.
    A strict size reduction here would indicate different replay semantics or
    an implementation error, not a valid dormant-padding normalization.
    """
    first = replay_candidate(arrivals, candidate)
    kernel = output_tree_cells(first["rows"])
    if kernel != first["cells"]:
        raise RuntimeError("Output kernel is not identical under current replay")
    return replay_candidate(arrivals, kernel, source="output_kernel_identity")


def canonical_cells(tree) -> frozenset[tuple[int, int]]:
    """Canonical network of a full last-output tree: tree cells + missing roots."""
    leaves = tree_leaves(tree)
    if leaves != tuple(range(len(leaves))):
        raise ValueError("Canonical tree must have leaves 0,...,N-1")
    return frozenset(tree_cells(tree) | {(0, x) for x in range(1, len(leaves))})


def cascade_tree(lo: int, hi: int):
    """Left comb: every right child is a leaf; leaf lo has maximum depth."""
    if lo == hi:
        return lo
    return (cascade_tree(lo, hi - 1), hi)


# ---------------------------------------------------------------------------
# Terminal rules and generalized Snir bound
# ---------------------------------------------------------------------------


def minimum_delay(arrivals) -> Fraction:
    a = _profile(arrivals)
    n = len(a)
    G = {}
    for i, value in enumerate(a):
        G[i, i] = value
    for length in range(2, n + 1):
        for lo in range(n - length + 1):
            hi = lo + length - 1
            G[lo, hi] = min(
                1 + max(G[lo, split], G[split + 1, hi])
                for split in range(lo, hi)
            )
    return G[0, n - 1]


def ripple_levels(arrivals) -> tuple[Fraction, ...]:
    a = _profile(arrivals)
    levels = [a[0]]
    for x in range(1, len(a)):
        levels.append(1 + max(levels[-1], a[x]))
    return tuple(levels)


def ripple_delay(arrivals) -> Fraction:
    return ripple_levels(arrivals)[-1]


def ripple_witness(arrivals):
    a = _profile(arrivals)
    return replay_candidate(a, {(0, x) for x in range(1, len(a))},
                            source="ripple_terminal")


def snir_parameters(arrivals):
    a = _profile(arrivals)
    n = len(a)
    e_min = max([a[0]] + [a[v] - v + 1 for v in range(1, n)])
    D_ripple = n - 1 + e_min
    f = n - 1 + D_ripple
    assert D_ripple == ripple_delay(a)
    return {"e_min": e_min, "D_ripple": D_ripple, "f": f}


def snir_lower_bound(arrivals, D) -> int:
    """Rigorous integer lower bound for any feasible exact/budget query."""
    n = len(_profile(arrivals))
    f = snir_parameters(arrivals)["f"]
    return max(n - 1, ceil_fraction(f - F(D)))


def terminal_query(arrivals, D, exact: bool):
    """Apply D_min and ripple rules; never confuse exact and budget tails."""
    a = _profile(arrivals)
    D = F(D)
    n = len(a)
    D_min = minimum_delay(a)
    D_ripple = ripple_delay(a)
    base = {
        "D_min": D_min,
        "D_ripple": D_ripple,
        "D_ser": D_ripple,
        "snir_lower": snir_lower_bound(a, D),
    }
    if D < D_min:
        return {**base, "status": "infeasible", "certificate": "D_below_G"}
    if not exact and D >= D_ripple:
        return {**base, "status": "size_optimal", "cost": n - 1,
                "witness": ripple_witness(a), "certificate": "budget_ripple"}
    if exact and D == D_ripple:
        return {**base, "status": "size_optimal", "cost": n - 1,
                "witness": ripple_witness(a), "certificate": "exact_ripple"}
    if D == D_min:
        return {**base, "status": "terminal_metadata",
                "exact_equals_budget": True, "critical_output": n - 1,
                "note": "Size optimization is still required"}
    return {**base, "status": "not_terminal"}


# ---------------------------------------------------------------------------
# Exact tree-family DAG: support, weighted remaining cost, tree iteration
# ---------------------------------------------------------------------------


def _state_order(state):
    lo, hi, level, depth = state
    return (lo, hi, level, -1 if depth is None else depth)


class TreeFamily:
    """Exact interval-DP DAG for one output tree family.

    Budget mode admits root levels <= D.  Exact mode admits root level D.
    If critical_input=v is supplied in exact mode, the root states additionally
    require depth_T(v)=D-a_v, which is the pinned critical-pair condition.
    States carry (interval, root level, critical depth or None), so no tree
    enumeration is needed for support or weighted remaining-cost DP.
    """

    def __init__(self, arrivals, output: int, D, exact: bool = False,
                 critical_input: Optional[int] = None):
        self.a = _profile(arrivals)
        self.n = len(self.a)
        self.output = output
        self.D = F(D)
        self.exact = exact
        self.critical_input = critical_input
        if not (0 <= output < self.n):
            raise ValueError("Invalid output index")
        if critical_input is not None and not (0 <= critical_input <= output):
            raise ValueError("Critical input must belong to the output interval")
        if exact and critical_input is not None:
            self.required_depth = self.D - self.a[critical_input]
        else:
            self.required_depth = None
        self.transitions: dict[tuple, list[tuple]] = {}
        self.states_by_interval: dict[tuple[int, int], list[tuple]] = {}
        self._build()

    def _add_state(self, state):
        lo, hi, _, _ = state
        self.states_by_interval.setdefault((lo, hi), []).append(state)
        self.transitions.setdefault(state, [])

    def _build(self):
        v = self.critical_input
        for i in range(self.output + 1):
            depth = 0 if v == i else None
            self._add_state((i, i, self.a[i], depth))
        for length in range(2, self.output + 2):
            for lo in range(self.output - length + 2):
                hi = lo + length - 1
                left_states = self.states_by_interval
                for split in range(lo, hi):
                    for ls in left_states[lo, split]:
                        for rs in left_states[split + 1, hi]:
                            level = 1 + max(ls[2], rs[2])
                            if v is not None and lo <= v <= split:
                                depth = None if ls[3] is None else ls[3] + 1
                            elif v is not None and split + 1 <= v <= hi:
                                depth = None if rs[3] is None else rs[3] + 1
                            else:
                                depth = None
                            state = (lo, hi, level, depth)
                            if state not in self.transitions:
                                self._add_state(state)
                            self.transitions[state].append((split, ls, rs))
        for states in self.states_by_interval.values():
            states.sort(key=_state_order)
        for state in self.transitions:
            self.transitions[state].sort(
                key=lambda tr: (tr[0], _state_order(tr[1]), _state_order(tr[2])))

    @property
    def root_states(self) -> tuple[tuple, ...]:
        states = []
        for state in self.states_by_interval.get((0, self.output), []):
            level, depth = state[2], state[3]
            if (not self.exact and level > self.D) or \
                    (self.exact and level != self.D):
                continue
            if self.required_depth is not None and depth != self.required_depth:
                continue
            states.append(state)
        return tuple(states)

    @property
    def feasible(self) -> bool:
        return bool(self.root_states)

    def supported_cells(self) -> frozenset[tuple[int, int]]:
        """Cells in at least one tree of this family (forward DAG reachability)."""
        seen = set()
        stack = list(self.root_states)
        cells = set()
        while stack:
            state = stack.pop()
            if state in seen:
                continue
            seen.add(state)
            lo, hi = state[0], state[1]
            if lo == hi:
                continue
            cells.add((lo, hi))
            for _, left, right in self.transitions[state]:
                stack.append(left)
                stack.append(right)
        return frozenset(cells)

    def min_cost_tree(self, zero_cells=frozenset()):
        """Minimum number of cells outside zero_cells, with a backpointer tree."""
        zero_cells = frozenset(zero_cells)

        @lru_cache(maxsize=None)
        def solve(state):
            lo, hi = state[0], state[1]
            if lo == hi:
                return 0, lo
            best = None
            for split, left, right in self.transitions[state]:
                lc, lt = solve(left)
                rc, rt = solve(right)
                cost = lc + rc + (0 if (lo, hi) in zero_cells else 1)
                tree = (lt, rt)
                key = (cost, split, _state_order(left), _state_order(right))
                if best is None or key < best[0]:
                    best = (key, cost, tree)
            if best is None:
                return inf, None
            return best[1], best[2]

        best = None
        for root in self.root_states:
            cost, tree = solve(root)
            key = (cost, _state_order(root))
            if best is None or key < best[0]:
                best = (key, cost, tree)
        if best is None:
            return None
        return {"cost": best[1], "tree": best[2], "cells": tree_cells(best[2])}

    def iter_trees(self, zero_cells=frozenset(), limit: int = 32) -> Iterator:
        """Bounded tree iteration, heuristically ordered by overlap.

        This is a candidate generator, not an exhaustive fallback.  For full
        exhaustion the backend must remove ``limit`` and account for all states.
        """
        if limit <= 0:
            return
        zero_cells = frozenset(zero_cells)
        cost_cache = {}

        def costs(state):
            if state in cost_cache:
                return cost_cache[state]
            if state[0] == state[1]:
                cost_cache[state] = 0
                return 0
            best = inf
            for _, left, right in self.transitions[state]:
                value = costs(left) + costs(right) + (
                    0 if (state[0], state[1]) in zero_cells else 1)
                best = min(best, value)
            cost_cache[state] = best
            return best

        def transition_key(tr):
            split, left, right = tr
            return (costs(left) + costs(right), split,
                    _state_order(left), _state_order(right))

        def generate(state):
            if state[0] == state[1]:
                yield state[0]
                return
            for split, left, right in sorted(
                    self.transitions[state], key=transition_key):
                for lt in generate(left):
                    for rt in generate(right):
                        yield (lt, rt)

        emitted = 0
        for root in sorted(self.root_states,
                           key=lambda s: (costs(s), _state_order(s))):
            for tree in generate(root):
                yield tree
                emitted += 1
                if emitted >= limit:
                    return


def support_mask(families: Iterable[TreeFamily]) -> frozenset[tuple[int, int]]:
    """Exact static support mask for at-most-K / increasing-size search."""
    families = tuple(families)
    if any(not family.feasible for family in families):
        return frozenset()
    return frozenset().union(*(family.supported_cells() for family in families)) \
        if families else frozenset()


def root_adjusted_r_bound(S, remaining: Iterable[TreeFamily]):
    """|S|+|Q(S)|+max rho_x(S), avoiding future-root double counting."""
    S = frozenset(S)
    remaining = tuple(remaining)
    if not remaining:
        return {"bound": len(S), "root_count": 0, "rhos": {},
                "old_bound": len(S), "argmax": None}
    Q = frozenset({(0, f.output) for f in remaining} - S)
    zero = S | Q
    rhos, old_rhos, trees = {}, {}, {}
    for family in remaining:
        item = family.min_cost_tree(zero)
        old = family.min_cost_tree(S)
        rhos[family.output] = inf if item is None else item["cost"]
        old_rhos[family.output] = inf if old is None else old["cost"]
        trees[family.output] = None if item is None else item["tree"]
    max_rho = max(rhos.values())
    argmax = max(rhos, key=lambda x: (rhos[x], -x))
    old_bound = len(S) + max(old_rhos.values())
    bound = len(S) + len(Q) + max_rho
    return {"bound": bound, "root_count": len(Q), "Q": Q,
            "rhos": rhos, "argmax": argmax, "argmax_tree": trees[argmax],
            "old_bound": old_bound, "old_rhos": old_rhos}


class UnionStateMemo:
    """Union-state dominance for fixed formulation/critical pair/stage."""

    def __init__(self):
        self.best_defect = {}
        self.hits = 0
        self.inserts = 0

    def should_skip(self, formulation, critical_pair, stage: int, S,
                    defect=0) -> bool:
        key = (formulation, critical_pair, stage, frozenset(S))
        defect = F(defect)
        previous = self.best_defect.get(key)
        if previous is None:
            self.best_defect[key] = defect
            self.inserts += 1
            return False
        self.hits += 1
        if previous <= defect:
            return True
        self.best_defect[key] = defect
        return False

    def clear(self):
        """Eviction affects performance only; it does not affect completeness."""
        self.best_defect.clear()


# ---------------------------------------------------------------------------
# One-cell gap and replayed output-tree neighborhood
# ---------------------------------------------------------------------------


@dataclass
class SearchOutcome:
    status: str                 # found | exhausted | timeout
    candidate: object = None
    detail: str = ""


def critical_pair_worklist(pair_bounds: dict, K: int, pinned_nonempty) -> list:
    """Keep every potentially feasible pair; bound/empty-family filters only."""
    answer = []
    for pair, value in pair_bounds.items():
        value = F(value)
        if value > K or not pinned_nonempty(pair):
            continue
        answer.append((K - value, -value, pair, value))
    answer.sort(key=lambda item: (item[0], item[1], item[2]))
    return [{"pair": pair, "lower": value, "delta": K - value}
            for _, _, pair, value in answer]


def close_one_cell_gap(arrivals, D, exact: bool, verified_lower, incumbent,
                       search: Callable[[int], SearchOutcome]):
    """Run the at-most-(U-1) protocol when U=ceil(L)+1.

    ``search`` must be complete when it reports ``exhausted``.  A timeout is
    returned as unresolved.  A found candidate is never trusted before replay.
    """
    if isinstance(verified_lower, dict):
        verified_lower = verified_lower["value"]
    lower = F(verified_lower)
    current = replay_candidate(arrivals, incumbent, D, exact,
                               source="one_cell_incumbent")
    U = current["cost"]
    K = ceil_fraction(lower)
    if U != K + 1:
        return {"status": "not_applicable", "lower": lower,
                "upper": U, "witness": current}
    outcome = search(K)
    if not isinstance(outcome, SearchOutcome):
        outcome = SearchOutcome(**outcome)
    if outcome.status == "found":
        witness = replay_candidate(arrivals, outcome.candidate, D, exact,
                                   source="one_cell_found")
        if witness["cost"] < K:
            raise RuntimeError("A network below the verified lower bound appeared")
        if witness["cost"] != K:
            raise RuntimeError("at-most-K search returned an oversized network")
        return {"status": "size_optimal", "cost": K, "lower": lower,
                "witness": witness, "certificate": "one_cell_witness"}
    if outcome.status == "exhausted":
        return {"status": "size_optimal", "cost": U, "lower": lower,
                "witness": current, "certificate": "one_cell_exhaustion",
                "target_K": K}
    if outcome.status == "timeout":
        return {"status": "unresolved", "lower": lower, "upper": U,
                "witness": current, "target_K": K,
                "reason": outcome.detail or "timeout"}
    raise ValueError(f"Unknown search status {outcome.status}")


def pinned_family_factory(arrivals, D, critical_pair):
    """Factory for exact neighborhood search at one fixed critical pair (y,v)."""
    a = _profile(arrivals)
    D = F(D)
    y, v = critical_pair
    # Validate the pinned family eagerly, including its depth arithmetic.
    TreeFamily(a, y, D, exact=True, critical_input=v)

    def factory(x, _current):
        if x == y:
            return TreeFamily(a, x, D, exact=True, critical_input=v)
        return TreeFamily(a, x, D, exact=False)
    return factory


def output_neighborhood(arrivals, D, incumbent, exact: bool = False,
                        family_factory: Optional[Callable] = None,
                        replace_count: int = 1, tree_limit: int = 16,
                        candidate_limit: int = 256):
    """One-/two-output replacement with replay and optional output kernel.

    This is only an upper-bound improvement.  For exact-delay queries the
    caller supplies ``family_factory(x, current_witness)``; it must use a
    pinned family when replacing the corresponding critical output.  Final
    exact replay remains mandatory regardless of the factory.
    """
    a = _profile(arrivals)
    current = replay_candidate(a, incumbent, D, exact,
                               source="neighborhood_incumbent")
    if exact and family_factory is None:
        raise ValueError("Exact neighborhood needs a pinned family_factory")
    if family_factory is None:
        family_factory = lambda x, _: TreeFamily(a, x, D, exact=False)
    if replace_count not in (1, 2):
        raise ValueError("Only one-/two-output replacement is supported")
    trees = [None] + [output_tree(current["rows"], x)
                      for x in range(1, len(a))]
    best = current
    seen_unions = set()
    tested = invalid = 0
    truncated = False

    stop = False
    for replaced in combinations(range(1, len(a)), replace_count):
        if stop:
            break
        base = frozenset().union(*(
            tree_cells(trees[x]) for x in range(1, len(a))
            if x not in replaced
        )) if len(a) > replace_count else frozenset()
        options = []
        for x in replaced:
            family = family_factory(x, current)
            if not isinstance(family, TreeFamily):
                raise TypeError("family_factory must return TreeFamily")
            choices = list(family.iter_trees(base, limit=tree_limit))
            if not choices:
                options = []
                break
            options.append(choices)
        if not options:
            continue
        for choice in product(*options):
            union = frozenset(base | frozenset().union(*(
                tree_cells(tree) for tree in choice)))
            if union in seen_unions:
                continue
            seen_unions.add(union)
            if len(seen_unions) > candidate_limit:
                truncated = True
                stop = True
                break
            tested += 1
            try:
                candidate = replay_candidate(a, union, D, exact,
                                             source="tree_union_candidate")
                normalized = output_kernel(a, candidate)
                normalized = replay_candidate(a, normalized, D, exact,
                                              source="tree_union_kernel")
            except ValueError:
                invalid += 1
                continue
            if normalized["cost"] < best["cost"]:
                best = normalized
    return {"witness": best, "improved": best["cost"] < current["cost"],
            "tested": tested, "invalid": invalid, "truncated": truncated,
            "complete_for_infeasibility": False}


# ---------------------------------------------------------------------------
# Equality-zone suffix from a replayed zero-defect network
# ---------------------------------------------------------------------------


def build_equality_suffix(arrivals, start):
    """Delete one cell at a time down to ripple, replaying every step.

    The start can be any zero-defect network; it need not be a maximum-size
    (D_eq) network.  Consequently the returned chain certifies a suffix of the
    equality lattice, not the whole zone unless the start happens to be D_eq.
    """
    a = _profile(arrivals)
    f = snir_parameters(a)["f"]
    iv = (tuple(int(x) for x in a)
          if all(x.denominator == 1 for x in a) else None)
    current = replay_candidate(a, start, source="equality_start",
                               _integer_values=iv)
    if current["cost"] + current["delay"] != f:
        raise ValueError("Equality closure requires a zero-defect start")
    chain = [current]
    roots = {(0, x) for x in range(1, len(a))}
    while current["cost"] > len(a) - 1:
        next_witness = None
        for lo, hi in sorted(current["cells"] - roots):
            rows = list(current["rows"])
            rows[hi] &= ~(1 << lo)
            try:
                candidate = replay_candidate(
                    a, {"rows": tuple(rows)},
                    source="equality_one_cell_deletion",
                    include_cells=False, raw=True, _integer_values=iv)
            except ValueError:
                continue
            if candidate["cost"] + candidate["delay"] == f:
                next_witness = replay_candidate(
                    a, {"rows": candidate["rows"]},
                    source="equality_one_cell_deletion",
                    _integer_values=iv)
                break
        if next_witness is None:
            raise RuntimeError(
                "No equality-class deletion found before ripple; "
                "check the implementation and the zero-defect premise")
        if next_witness["cost"] != current["cost"] - 1 or \
                next_witness["delay"] != current["delay"] + 1:
            raise RuntimeError("Equality deletion did not make the expected step")
        chain.append(next_witness)
        current = next_witness
    if current["cells"] != frozenset(roots) or \
            current["delay"] != ripple_delay(a):
        raise RuntimeError("Equality chain did not terminate at ripple")
    return chain


def zonal_query_from_suffix(arrivals, D, exact: bool, chain):
    """Answer exact lattice points and continuous budget queries in a suffix."""
    a = _profile(arrivals)
    D = F(D)
    if not chain:
        raise ValueError("Empty equality suffix")
    E0 = chain[0]["delay"]
    D_ripple = ripple_delay(a)
    f = snir_parameters(a)["f"]
    lower = snir_lower_bound(a, D)
    if exact:
        delta = D - E0
        if delta.denominator == 1:
            j = delta.numerator
            if 0 <= j < len(chain):
                witness = chain[j]
                if witness["delay"] != D:
                    raise RuntimeError("Equality lattice indexing error")
                return {"status": "size_optimal", "cost": witness["cost"],
                        "witness": witness, "lower": lower,
                        "certificate": "equality_lattice_suffix"}
        if E0 < D < D_ripple:
            j = min(max(floor_fraction(D - E0), 0), len(chain) - 1)
            return {"status": "unresolved", "lower": lower,
                    "reason": "intermediate_exact_delay_in_equality_suffix",
                    "pareto_dominated_by": chain[j],
                    "note": "Do not discard this point from the exact spectrum"}
        return {"status": "not_applicable", "lower": lower}
    if E0 <= D <= D_ripple:
        j = min(max(floor_fraction(D - E0), 0), len(chain) - 1)
        witness = chain[j]
        expected = ceil_fraction(f - D)
        if witness["delay"] > D or witness["cost"] != expected:
            raise RuntimeError("Budget equality-zone witness/size mismatch")
        return {"status": "size_optimal", "cost": expected,
                "witness": witness, "lower": lower,
                "certificate": "equality_budget_suffix"}
    return {"status": "not_applicable", "lower": lower}


# ---------------------------------------------------------------------------
# Strict real tail: exact tree DP with stabilized witness recovery
# ---------------------------------------------------------------------------


class StrictTailTreeDP:
    """Maximize d_T(0) among trees of exact root delay D.

    ``value(l,r,h,q)`` implements F_(l,r)(h,q) from the zonal draft.  Witness
    recovery searches optimal transitions for the stabilized form required by
    the canonical-network delay theorem.
    """

    def __init__(self, arrivals, D):
        self.a = _profile(arrivals)
        self.n = len(self.a)
        self.D = F(D)
        self.c = tuple(floor_fraction(self.D - a) for a in self.a)

    @lru_cache(maxsize=None)
    def value(self, lo: int, hi: int, h: int, q: int):
        if q not in (0, 1) or h > self.n:
            return -inf
        if lo == hi:
            if h <= self.c[lo] and (q == 0 or self.a[lo] + h == self.D):
                return 0
            return -inf
        best = -inf
        for split in range(lo + 1, hi + 1):
            for ql in (0, 1):
                qr = q - ql
                if qr not in (0, 1):
                    continue
                right = self.value(split, hi, h + 1, qr)
                if right == -inf:
                    continue
                left = self.value(lo, split - 1, h + 1, ql)
                if left == -inf:
                    continue
                best = max(best, 1 + left)
        return best

    def optimal_transitions(self, lo: int, hi: int, h: int, q: int):
        optimum = self.value(lo, hi, h, q)
        for split in range(lo + 1, hi + 1):
            for ql in (0, 1):
                qr = q - ql
                if qr not in (0, 1):
                    continue
                right = self.value(split, hi, h + 1, qr)
                if right == -inf:
                    continue
                left = self.value(lo, split - 1, h + 1, ql)
                if left != -inf and 1 + left == optimum:
                    yield split, ql, qr

    def cascade_feasible(self, lo: int, hi: int, h: int) -> bool:
        tree = cascade_tree(lo, hi)
        return all(h + depth <= self.c[v]
                   for v, depth in tree_depths(tree).items())

    def build_stable(self, lo: int, hi: int, h: int, q: int):
        if lo == hi:
            if self.value(lo, hi, h, q) == -inf:
                raise RuntimeError("Attempt to recover an infeasible tail leaf")
            return lo
        for split, ql, qr in self.optimal_transitions(lo, hi, h, q):
            if split < hi:
                # Nontrivial right branch: cascade left, critical flag right.
                if ql != 0 or qr != q:
                    continue
                if not self.cascade_feasible(lo, split - 1, h + 1):
                    continue
                left = cascade_tree(lo, split - 1)
                right = self.build_stable(split, hi, h + 1, qr)
                return (left, right)
            # Right leaf: stabilize the left branch.  The critical leaf may
            # be either in the left branch or the right leaf itself.
            left = self.build_stable(lo, hi - 1, h + 1, ql)
            return (left, hi)
        raise RuntimeError(
            "No stabilized optimal tail backpointer; arbitrary recovery "
            "would not be safe for canonical-network replay")

    def solve(self):
        optimum = self.value(0, self.n - 1, 0, 1)
        if optimum == -inf:
            return None
        tree = self.build_stable(0, self.n - 1, 0, 1)
        depths = tree_depths(tree)
        if depths[0] != optimum or tree_delay(tree, self.a) != self.D:
            raise RuntimeError("Tail DP backpointer disagrees with its value")
        return {"depth0": optimum, "tree": tree,
                "cells": canonical_cells(tree)}


def strict_tail_query(arrivals, D):
    """Certified exact-delay answer for D>D_ripple, with replayed witness."""
    a = _profile(arrivals)
    D = F(D)
    D_ripple = ripple_delay(a)
    lower = snir_lower_bound(a, D)
    if D <= D_ripple:
        return {"status": "not_applicable", "lower": lower,
                "D_ripple": D_ripple}
    dp = StrictTailTreeDP(a, D)
    result = dp.solve()
    if result is None:
        return {"status": "infeasible", "lower": lower,
                "certificate": "strict_tail_empty_tree_family",
                "D_ripple": D_ripple}
    expected = 2 * len(a) - 2 - result["depth0"]
    try:
        witness = replay_candidate(a, result["cells"], D, exact=True,
                                   source="strict_tail_canonical_tree")
    except ValueError as exc:
        raise RuntimeError(f"Stabilized tail candidate failed replay: {exc}") from exc
    if witness["cost"] != expected:
        raise RuntimeError("Tail canonical size formula disagrees with replay")
    return {"status": "size_optimal", "cost": expected, "witness": witness,
            "lower": lower, "certificate": "strict_tail_tree_dp",
            "tree": result["tree"], "D_ripple": D_ripple}


# ---------------------------------------------------------------------------
# Combined fast stage (remaining points still go to LP/fallback)
# ---------------------------------------------------------------------------


def fast_query(arrivals, D, exact: bool, incumbents=(),
               full_zone: bool = False, zone=None):
    """Apply terminal, zonal and strict-tail rules before the old pipeline.

    If ``full_zone`` is true (or a computed ``zone`` is supplied), direct exact
    spectral membership first closes the complete equality zone.  This direct
    memoized implementation carries no polynomial worst-case claim.  Otherwise
    only suffixes supplied by replayed incumbents are used.

    No LP optimality or fallback completeness is claimed here.  If no fast rule
    closes the point, the status is ``unresolved`` and ``snir_lower`` can be
    combined with independently verified charge bounds.
    """
    a = _profile(arrivals)
    D = F(D)
    terminal = terminal_query(a, D, exact)
    if terminal["status"] in ("size_optimal", "infeasible"):
        return terminal
    if exact and D > ripple_delay(a):
        return strict_tail_query(a, D)

    computed_zone = zone
    if full_zone or computed_zone is not None:
        if computed_zone is None:
            from fronts.zones.equality_zone import compute_equality_zone
            computed_zone = compute_equality_zone(a)
        from fronts.zones.equality_zone import query_equality_zone
        zonal = query_equality_zone(computed_zone, D, exact)
        if zonal["status"] in ("size_optimal", "unresolved"):
            zonal["equality_suffix"] = computed_zone["chain"]
            zonal["zone_stats"] = computed_zone["stats"]
            return zonal

    zero_defect = []
    invalid = 0
    f = snir_parameters(a)["f"]
    for candidate in incumbents:
        try:
            witness = replay_candidate(a, candidate, source="fast_incumbent")
        except ValueError:
            invalid += 1
            continue
        if witness["cost"] + witness["delay"] == f:
            zero_defect.append(witness)
    zero_defect.sort(key=lambda w: (w["delay"], w["cost"], w["rows"]))
    for witness in zero_defect:
        if not exact and witness["delay"] > D:
            continue
        chain = build_equality_suffix(a, witness)
        answer = zonal_query_from_suffix(a, D, exact, chain)
        if answer["status"] in ("size_optimal", "unresolved"):
            answer["invalid_incumbents"] = invalid
            answer["equality_suffix"] = chain
            return answer

    answer = {"status": "unresolved", "lower": terminal["snir_lower"],
              "snir_lower": terminal["snir_lower"],
              "reason": "fast_rules_not_applicable",
              "invalid_incumbents": invalid}
    if terminal["status"] == "terminal_metadata":
        answer.update({"exact_equals_budget": True,
                       "critical_output": terminal["critical_output"],
                       "D_min": terminal["D_min"]})
    if computed_zone is not None:
        answer.update({"D_eq": computed_zone["D_eq"],
                       "C_max": computed_zone["C_max"],
                       "zone_stats": computed_zone["stats"]})
    return answer
