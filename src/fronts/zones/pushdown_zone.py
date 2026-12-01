"""Pushdown-summary membership for the equality-zone boundary.

The implementation follows the pushdown construction in the colleague note
``Про вычисление зоны равенства.md`` and the commented appendix
``app:deqpushdownpoly`` of ``Article2_Snir(4).tex``.  The direct spectral
recursion is encoded as a pushdown transition system; reachability summaries
``R(p,g,q)`` are saturated once and reused between binary-search queries.

This module intentionally implements membership only.  Witness construction is
kept in the direct equality-zone automaton and can be attached to the certified
``C_max`` later.
"""
from __future__ import annotations

from collections import deque
from fractions import Fraction
from time import perf_counter

from fronts.zones import accelerations as c


BOTTOM = -1
FIN = ("FIN",)


class PushdownMembership:
    """Incremental pushdown-summary solver for ``d in S_D(a)``."""

    def __init__(self, arrivals, max_gap: int | None = None):
        self.a = c._profile(arrivals)
        self.n = len(self.a)
        if self.n == 0:
            raise ValueError("empty profile")

        ell = self.a[0]
        self.ripple_prefix = [ell]
        for x in self.a[1:]:
            ell = max(ell + 1, x + 1)
            self.ripple_prefix.append(ell)
        self.f = (self.n - 1) + self.ripple_prefix[-1]
        self._floor_f = c.floor_fraction(self.f)
        self._base_limit = [c.floor_fraction(self.f - x) for x in self.a]
        self._residual_eq = [self.f - x - 1 for x in self.a]
        self._initial_r = self.f - self.a[0]

        self.max_gap = self.n + 1 if max_gap is None else int(max_gap)
        if self.max_gap < self.n + 1:
            # a smaller cap keeps the automaton sound but can silently
            # lose completeness; refuse instead of reporting a
            # polynomial-worst-case claim over a truncated system
            raise ValueError(
                f"max_gap={max_gap} < n+1={self.n + 1}: the pushdown "
                "system may become incomplete")
        self.gaps = tuple(range(1, self.max_gap + 1))
        self.symbols = self.gaps + (BOTTOM,)
        self.max_chain = self.n + 2
        self.max_floor = 3 * self.n + 3

        self._state_ids: dict[tuple, int] = {FIN: 0}
        self._state_repr: list[tuple] = [FIN]
        self._expanded: bytearray = bytearray(1)
        self.rules: set[tuple] = set()
        self.summaries: dict[tuple[int, int], set[int]] = {
            (0, g): {0} for g in self.symbols
        }
        # gaps with a nonempty summary bucket per state, so nop/push/
        # child1 propagation iterates only live (state, gap) pairs
        # instead of scanning all symbols
        self._active_gaps: dict[int, set[int]] = {0: set(self.symbols)}
        self._nop_index: dict[int, list[int]] = {}
        self._inc_index: dict[tuple[int, int], list[int]] = {}
        self._child1_index: dict[tuple[int, int], list[int]] = {}
        self._child1_by_mid: dict[int, list[tuple[int, int]]] = {}
        self._summary_queue: deque[tuple[int, int, int]] = deque(
            (0, g, 0) for g in self.symbols
        )
        self._processed = 0
        self._construct_s = 0.0
        self._saturate_s = 0.0
        # queue order only affects how fast the fixpoint answers the
        # current query (saturation is confluent); FIFO spreads the
        # initial summaries level by level, LIFO dives depth-first
        self._fifo = True

    # ------------------------------------------------------------------
    # state/rule construction
    # ------------------------------------------------------------------

    @staticmethod
    def _valid_chain(epsilon: int, t: int, floor: int) -> bool:
        return epsilon >= 0 and t >= 1 and floor >= 1

    def _push_ones_rules(self, source: tuple, target: tuple, count: int):
        if count == 0:
            yield ("nop", source, target)
        else:
            yield ("nop", source, ("X", count, target))

    def _rules_for(self, state: tuple):
        kind = state[0]
        if kind == "X":
            _, count, target = state
            if count > 0:
                yield ("push", state, ("X", count - 1, target), 1)
            else:
                yield ("nop", state, target)
            return

        _, m, r = state[0:3]
        if m < 1 or r > self._floor_f:
            return
        base = self._base_limit[m - 1]
        if kind == "D":
            if m == 1:
                initial = self._initial_r
                if initial.denominator == 1 and r == initial.numerator:
                    yield ("nop", state, FIN)
                return
            ell = self.ripple_prefix[m - 2]
            if r + 1 <= base:
                yield ("nop", state, ("D", m - 1, r + 1))
                yield ("nop", state, ("B", m - 1, r, 1))
            if r + 2 <= base:
                yield ("nop", state, ("F", m - 1, r, 0, 1, 2))
            cascade = self._residual_eq[m - 1]
            if cascade.denominator == 1 and r == cascade.numerator \
                    and self.a[m - 1] > ell:
                yield ("nop", state, FIN)
            return

        if kind == "B":
            _, _, _, delta = state
            if delta < 1 or delta > self.max_chain:
                return
            if r + delta + 1 <= base and delta + 1 <= self.max_chain:
                yield ("nop", state, ("B", m - 1, r, delta + 1))
            # floor = delta + t + 1 is monotone in t, and epsilon + t is
            # the constant delta + 1: bound the loop by the first guard
            # violation instead of scanning to delta + 1
            if delta + 1 > self.max_chain:
                return
            for t in range(1, delta + 2):
                floor = delta + t + 1
                if floor > self.max_floor or r + floor > base:
                    break
                epsilon = delta - t + 1
                target = ("F", m - 1, r, epsilon, t, floor)
                yield from self._push_ones_rules(state, target, t - 1)
            return

        if kind != "F":
            return
        _, _, _, epsilon, t, floor = state
        if not self._valid_chain(epsilon, t, floor):
            return
        if floor > self.max_floor or epsilon + t > self.max_chain:
            return
        ell = self.ripple_prefix[m - 2]
        max_gap = self.max_gap

        # (E0a), present only for the equality-class terminal chain.
        # E0a removes the last floor and decreases the remaining floors
        # by one (s_j' = s_j - 1); a pop exists only for gap <= floor - 2.
        if epsilon == 0 and r + floor <= base:
            if t == 1:
                yield ("nop", state, ("D", m - 1, r + 1))
            else:
                for gap in range(1, min(max_gap, floor - 2) + 1):
                    target = ("F", m - 1, r + 1, 0, t - 1, floor - gap - 1)
                    yield ("pop", state, target, (gap,))

        # Bare-row branches i=0,...,epsilon.  The depth guard is monotone
        # in i, so the first violation ends the loop.
        for i in range(epsilon + 1):
            if r + floor + i > base:
                break
            if t + i == 1:
                if epsilon + 1 <= self.max_chain:
                    yield ("nop", state, ("B", m - 1, r, epsilon + 1))
                continue
            next_epsilon = epsilon - i + 1
            next_t = t + i - 1
            if t >= 2 and i == 0:
                # tau^0 without its last component removes the current top
                # gap; a pop exists only for gap <= floor - 1, and with
                # t >= 2 the remaining chain checks hold automatically
                for gap in range(1, min(max_gap, floor - 1) + 1):
                    target = ("F", m - 1, r, next_epsilon, next_t,
                              floor - gap)
                    yield ("pop", state, target, (gap,))
                continue
            next_floor = floor + i
            if not self._valid_chain(next_epsilon, next_t, next_floor):
                continue
            if next_floor > self.max_floor or next_epsilon + next_t > self.max_chain:
                continue
            target = ("F", m - 1, r, next_epsilon, next_t, next_floor)
            ones = i - 1
            if t >= 2:
                # Replace the current top gap g by g+1 and add i-1 unit gaps.
                if ones == 0:
                    yield ("inc", state, target, self.gaps[:-1])
                else:
                    yield ("inc", state, ("X", ones, target), self.gaps[:-1])
            else:
                yield from self._push_ones_rules(state, target, ones)

        # Final nonempty-row branch.
        if r + floor + epsilon + 1 <= base:
            next_t = t + epsilon
            next_floor = floor + epsilon + 1
            if next_floor <= self.max_floor and next_t <= self.max_chain:
                target = ("F", m - 1, r, 0, next_t, next_floor)
                ones = epsilon
                if t >= 2:
                    if ones == 0:
                        yield ("inc", state, target, self.gaps[:-1])
                    else:
                        yield ("inc", state, ("X", ones, target), self.gaps[:-1])
                else:
                    yield from self._push_ones_rules(state, target, ones)

        # Cascade branch for a bare terminal chain.
        cascade = self._residual_eq[m - 1]
        if epsilon == 0 and t == 1 and floor == 1 \
                and cascade.denominator == 1 and r == cascade.numerator \
                and self.a[m - 1] > ell:
            yield ("nop", state, FIN)

    def _id_for_state(self, state: tuple) -> int:
        state_id = self._state_ids.get(state)
        if state_id is None:
            state_id = len(self._state_repr)
            self._state_ids[state] = state_id
            self._state_repr.append(state)
            self._expanded.extend(b"\x00" * (state_id + 1 - len(self._expanded)))
        return state_id

    def _add_rule(self, rule: tuple) -> None:
        source_id = self._id_for_state(rule[1])
        target_id = self._id_for_state(rule[2])
        rule_id = (rule[0], source_id, target_id) if len(rule) == 3 \
            else (rule[0], source_id, target_id, rule[3])
        if rule_id in self.rules:
            return
        self.rules.add(rule_id)
        self._index_rule(rule_id)
        self._add_state(rule[2])

    def _add_state(self, state: tuple) -> None:
        state_id = self._id_for_state(state)
        if state == FIN or self._expanded[state_id]:
            return
        self._expanded[state_id] = 1
        for rule in self._rules_for(state):
            self._add_rule(rule)

    # ------------------------------------------------------------------
    # incremental summary saturation
    # ------------------------------------------------------------------

    def _add_summary(self, source: int, gap: int, target: int) -> bool:
        key = (source, gap)
        bucket = self.summaries.get(key)
        if bucket is None:
            bucket = set()
            self.summaries[key] = bucket
            self._active_gaps.setdefault(source, set()).add(gap)
        if target in bucket:
            return False
        bucket.add(target)
        self._summary_queue.append((source, gap, target))
        return True

    def _index_rule(self, rule: tuple) -> None:
        """Index a new rule and combine it with already known summaries."""
        kind = rule[0]
        source = rule[1]
        target = rule[2]

        if kind == "pop":
            for gap in rule[3]:
                self._add_summary(source, gap, target)
            return

        if kind == "nop":
            self._nop_index.setdefault(target, []).append(source)
            for gap in self._active_gaps.get(target, ()):
                for result in tuple(self.summaries[(target, gap)]):
                    self._add_summary(source, gap, result)
            return

        if kind == "inc":
            for gap in rule[3]:
                raised = gap + 1
                self._inc_index.setdefault((target, raised), []).append(source)
                for result in tuple(self.summaries.get((target, raised), ())):
                    self._add_summary(source, gap, result)
            return

        if kind == "push":
            pushed = rule[3]
            self._child1_index.setdefault((target, pushed), []).append(source)
            for middle in tuple(self.summaries.get((target, pushed), ())):
                for lower in self._active_gaps.get(middle, ()):
                    for result in tuple(self.summaries[(middle, lower)]):
                        self._add_summary(source, lower, result)

    def _process_summary(self, state: int, gap: int, target: int) -> None:
        for source in self._nop_index.get(state, ()):
            self._add_summary(source, gap, target)

        if gap > 0:
            for source in self._inc_index.get((state, gap), ()):
                self._add_summary(source, gap - 1, target)

        # ``state,gap,target`` is a child1 summary: gap is the newly pushed
        # symbol and target is the intermediate control state.
        child1_rules = self._child1_index.get((state, gap), ())
        if child1_rules:
            self._child1_by_mid.setdefault(target, []).append((state, gap))
            for source in child1_rules:
                for lower in self._active_gaps.get(target, ()):
                    for result in tuple(self.summaries[(target, lower)]):
                        self._add_summary(source, lower, result)

        # ``state,gap,target`` is a child2 summary: state is the intermediate
        # control reached after the pushed symbol is popped.
        for child1, pushed in self._child1_by_mid.get(state, ()):
            for source in self._child1_index.get((child1, pushed), ()):
                self._add_summary(source, gap, target)

    def _saturate(self, start_id: int | None = None) -> None:
        """Run the queue to exhaustion -- or stop as soon as the current
        membership query is answered (``start_id`` reaches FIN via
        BOTTOM).  Unprocessed entries stay queued for later queries.
        """
        t0 = perf_counter()
        queue = self._summary_queue
        summaries_get = self.summaries.get
        stop = start_id is not None
        popleft = queue.popleft if self._fifo else queue.pop
        while queue:
            state, gap, target = popleft()
            self._processed += 1
            self._process_summary(state, gap, target)
            if stop and 0 in summaries_get((start_id, BOTTOM), ()):
                break
        self._saturate_s += perf_counter() - t0

    # ------------------------------------------------------------------
    # public queries
    # ------------------------------------------------------------------

    def member_size(self, size) -> bool:
        """Return whether ``f(a)-size`` belongs to the equality spectrum."""
        if self.n == 0:
            raise ValueError("empty profile")
        residual = c.F(size)
        if residual.denominator != 1:
            raise ValueError("size must be an integer residual r=f-d")
        start = ("D", self.n, residual.numerator)
        start_id = self._id_for_state(start)
        t0 = perf_counter()
        self._add_state(start)
        self._construct_s += perf_counter() - t0
        self._saturate(start_id)
        return 0 in self.summaries.get((start_id, BOTTOM), ())

    def member_delay(self, delay) -> bool:
        return self.member_size(self.f - c.F(delay))

    def equality_boundary(self) -> tuple[Fraction, int]:
        """Return ``(D_eq, C_max)`` using monotone binary search."""
        if self.n == 1:
            return self.a[0], 0
        low, high = self.n - 1, 2 * self.n - 3
        best = None
        while low <= high:
            middle = (low + high) // 2
            if self.member_size(middle):
                best = middle
                low = middle + 1
            else:
                high = middle - 1
        if best is None or not self.member_size(best):
            raise RuntimeError("pushdown search did not confirm the ripple endpoint")
        return self.f - best, best

    def stats(self) -> dict:
        return {
            "algorithm": "pushdown_summary_saturation",
            "states": len(self._state_repr),
            "expanded_states": sum(self._expanded),
            "rules": len(self.rules),
            "summaries": sum(len(v) for v in self.summaries.values()),
            "iterations": self._processed,
            "construction_wall_s": round(self._construct_s, 6),
            "saturation_wall_s": round(self._saturate_s, 6),
            "wall_s": round(self._construct_s + self._saturate_s, 6),
            "max_gap": self.max_gap,
            "polynomial_worst_case_claimed": True,
        }


def equality_boundary(arrivals) -> tuple[Fraction, int, dict]:
    solver = PushdownMembership(arrivals)
    d_eq, c_max = solver.equality_boundary()
    return d_eq, c_max, solver.stats()
