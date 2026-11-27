"""Exact membership, C_max/D_eq and replayed witnesses for the equality zone.

This is a direct memoized implementation of the spectral recurrences in the
supplied zonal draft.  It is NOT the pushdown-summary algorithm: no polynomial
worst-case running-time claim is made for this module.  Arrival times and delays
are exact Fractions; defect and chain parameters remain integers.

Witness recovery is independently guarded.  A recursive branch proposes last-row
attachments, but a network is returned only after exact CellMap replay confirms
the requested spectral family, delay, defect, gap and terminal-chain floors.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations
from typing import Optional

from fronts.zones import accelerations as c


D_STATE = ("D",)


def B_state(delta: int):
    return ("B", int(delta))


def F_state(epsilon: int, floors):
    return ("F", int(epsilon), tuple(int(s) for s in floors))


class EqualityZoneAutomaton:
    """Direct memoized membership and guarded recursive witness recovery."""

    def __init__(self, arrivals):
        self.a = c._profile(arrivals)
        self.n = len(self.a)
        self._integer_values = (tuple(int(x) for x in self.a)
                                if all(x.denominator == 1 for x in self.a)
                                else None)
        self._memo = {}
        self._build_memo = {}
        self.membership_calls = 0
        self.branch_checks = 0
        self.attachment_candidates = 0

        # Prefix minima G(0,m-1) share one interval DP table.  Computing the
        # table once removes repeated O(m^3) minimum_delay calls in the guards.
        g = [[None] * self.n for _ in range(self.n)]
        for i, value in enumerate(self.a):
            g[i][i] = value
        for length in range(2, self.n + 1):
            for i in range(self.n - length + 1):
                j = i + length - 1
                best = None
                for k in range(i, j):
                    cand = 1 + max(g[i][k], g[k + 1][j])
                    if best is None or cand < best:
                        best = cand
                g[i][j] = best
        self._min_prefix = [g[0][m - 1] for m in range(1, self.n + 1)]
        del g

        ell = self.a[0]
        self._ripple_prefix = [ell]
        for x in self.a[1:]:
            ell = max(ell + 1, x + 1)
            self._ripple_prefix.append(ell)
        self._f_prefix = [m - 1 + self._ripple_prefix[m - 1]
                          for m in range(1, self.n + 1)]

    def _ripple(self, m: int) -> Fraction:
        return self._ripple_prefix[m - 1]

    @staticmethod
    def _valid_state(state) -> bool:
        if state == D_STATE:
            return True
        if not isinstance(state, tuple) or not state:
            return False
        if state[0] == "B":
            return len(state) == 2 and isinstance(state[1], int) and state[1] >= 1
        if state[0] != "F" or len(state) != 3:
            return False
        epsilon, floors = state[1], state[2]
        if not isinstance(epsilon, int) or epsilon < 0 or not floors:
            return False
        return (all(isinstance(s, int) for s in floors)
                and all(s >= 1 for s in floors)
                and all(x < y for x, y in zip(floors, floors[1:])))

    def _certainly_empty(self, m: int, state, d: Fraction) -> bool:
        """Only proved emptiness/horizon guards; no heuristic pruning."""
        if d < 0:
            return True
        ell = self._ripple(m)
        if state == D_STATE:
            # Every equality-class network has delay at most ripple and at
            # least the unrestricted minimum possible delay.
            return d > ell or d < self._min_prefix[m - 1]
        if state[0] == "B":
            delta = state[1]
            if delta > ell - 1 or d > ell - 1:
                return True
            # The penultimate output covers all arrivals before the last one.
            return d < delta + max(self.a[:m - 1])
        epsilon, floors = state[1], state[2]
        t = len(floors)
        if epsilon + t > ell or floors[-1] > ell or d > ell:
            return True
        lower = max(epsilon + t + self.a[0], floors[-1] + self.a[m - 1])
        return d < lower

    def transitions(self, m: int, state, d: Fraction):
        """Yield exactly the recurrence branches, without recursive acceptance.

        Each record contains the residual state/delay and the number of internal
        cells in the parent's last row.  The cascade has residual state None.
        """
        if m < 2:
            return
        x = self.a[m - 1]
        ell = self._ripple(m - 1)

        if state == D_STATE:
            yield {"branch": "E0a", "residual": D_STATE,
                   "residual_d": d - 1, "parent_t": 0,
                   "guard": d - 1 >= x}
            yield {"branch": "E0b", "residual": B_state(1),
                   "residual_d": d, "parent_t": 0,
                   "guard": d >= x + 1}
            yield {"branch": "E0c_cascade", "residual": None,
                   "residual_d": None, "parent_t": 0,
                   "guard": d == x + 1 and x > ell}
            yield {"branch": "E1", "residual": F_state(0, (2,)),
                   "residual_d": d, "parent_t": 1,
                   "guard": d >= x + 2}
            return

        if state[0] == "B":
            delta = state[1]
            yield {"branch": "B0", "residual": B_state(delta + 1),
                   "residual_d": d, "parent_t": 0,
                   "guard": d >= x + delta + 1}
            for t in range(1, delta + 2):
                floors = tuple(range(delta + 2, delta + t + 2))
                yield {"branch": f"B{t}", "residual": F_state(delta - t + 1, floors),
                       "residual_d": d, "parent_t": t,
                       "guard": d >= x + delta + t + 1}
            return

        epsilon, floors = state[1], state[2]
        t = len(floors)
        last = floors[-1]

        # (E0a), present only for an equality-class terminal chain.
        if epsilon == 0:
            if t == 1:
                residual = D_STATE
            else:
                residual = F_state(0, tuple(s - 1 for s in floors[:-1]))
            yield {"branch": "F_E0a", "residual": residual,
                   "residual_d": d - 1, "parent_t": 0,
                   "guard": d - 1 >= x + floors[0] - 1 if t == 1
                            else d - 1 >= x + last - 1}

        # Bare-row branches i=0,...,epsilon.  tau^i(s) without its last
        # component is s_1,...,s_{t-1},s_t+1,...,s_t+i.
        for i in range(epsilon + 1):
            if t + i == 1:
                residual = B_state(epsilon + 1)
            else:
                residual = F_state(
                    epsilon - i + 1,
                    floors[:-1] + tuple(last + j for j in range(1, i + 1)),
                )
            yield {"branch": f"F_bare_{i}", "residual": residual,
                   "residual_d": d, "parent_t": i,
                   "guard": d >= x + last + i}

        # Final nonempty-row branch (E1 after epsilon internal removals).
        residual_floors = floors[:-1] + tuple(
            last + j for j in range(1, epsilon + 2))
        yield {"branch": "F_last_nonempty", "residual": F_state(0, residual_floors),
               "residual_d": d, "parent_t": epsilon + 1,
               "guard": d >= x + last + epsilon + 1}

    def mem(self, m: int, state, d) -> bool:
        """Return exactly d in S_state(a_0,...,a_{m-1})."""
        d = c.F(d)
        key = (m, state, d)
        if key in self._memo:
            return self._memo[key]
        self.membership_calls += 1
        if not self._valid_state(state):
            self._memo[key] = False
            return False
        if m == 1:
            answer = state == D_STATE and d == self.a[0]
            self._memo[key] = answer
            return answer
        if m < 1 or m > self.n or self._certainly_empty(m, state, d):
            self._memo[key] = False
            return False

        answer = False
        for transition in self.transitions(m, state, d):
            self.branch_checks += 1
            if not transition["guard"]:
                continue
            residual = transition["residual"]
            if residual is None:
                answer = True
                break
            if self.mem(m - 1, residual, transition["residual_d"]):
                answer = True
                break
        self._memo[key] = answer
        return answer

    def matches(self, m: int, state, d, witness) -> bool:
        """Independent semantic check of a reconstructed spectral witness."""
        d = c.F(d)
        prefix = self.a[:m]
        try:
            if all(key in witness for key in ("cost", "outputs", "levels")):
                replayed = witness
            else:
                replayed = c.replay_candidate(
                    prefix, witness, d, exact=True,
                    source="equality_recovery_replay",
                    include_levels=True, raw=True,
                    _integer_values=(None if self._integer_values is None
                                     else self._integer_values[:m]))
        except ValueError:
            return False
        outputs = replayed["outputs"]
        levels = replayed["levels"]
        f = self._f_prefix[m - 1]
        defect = replayed["cost"] + d - f
        gap = d - outputs[-1]
        if state == D_STATE:
            return defect == 0
        if state[0] == "B":
            return defect == state[1] and gap == state[1]

        epsilon, floors = state[1], state[2]
        t = len(floors)
        if defect != epsilon or gap != epsilon:
            return False
        # Recover the terminal chain, not the number of last-row sources.
        # After one-cell removals its top vertex can be diagonal: a bare row
        # represents top(r)=r.  Otherwise an exact terminal chain has one
        # internal top cell.  The predecessor of top y is top(y-1).
        rows = replayed["rows"]

        def row_top(row):
            bits = rows[row]
            internal = [lo for lo in range(1, row) if (bits >> lo) & 1]
            if not internal:
                return row
            # The removable terminal vertex is the first internal source.
            # Earlier rows of an equality-class chain can retain several
            # internal sources after positive-defect prefixes are unrolled.
            return internal[0]

        reversed_ys = []
        y = row_top(m - 1)
        if y is None:
            return False
        reversed_ys.append(y)
        for _ in range(t - 1):
            row = reversed_ys[-1] - 1
            if row < 0:
                return False
            y = row_top(row)
            if y is None:
                return False
            reversed_ys.append(y)
        ys = list(reversed(reversed_ys))
        if any(y < 1 for y in ys):
            return False
        if any(ys[j] >= ys[j + 1] for j in range(t - 1)):
            return False
        # Explicitly check every off-diagonal chain cell; diagonal tops are
        # implicit.  CellMap replay has already checked the other companions.
        for j in range(t - 1):
            hi = ys[j + 1] - 1
            if ys[j] < hi and not ((rows[hi] >> ys[j]) & 1):
                return False
        if ys[-1] < m - 1 and not ((rows[m - 1] >> ys[-1]) & 1):
            return False
        o = [outputs[y - 1] for y in ys]
        if o[0] != d - epsilon - t:
            return False
        if any(o[j + 1] != o[j] + 1 for j in range(t - 1)):
            return False
        for j in range(t - 1):
            # p_j = L(y_{j+1}-1, y_j) <= d-s_j.
            if levels[ys[j + 1] - 1][ys[j]] > d - floors[j]:
                return False
        # q = L(m-1, y_t) <= d-s_t.
        return levels[m - 1][ys[-1]] <= d - floors[-1]

    def _attachments(self, residual, m: int, t: int):
        """Enumerate last rows; O(t) analytic prefilter per candidate.

        The residual prefix is replayed ONCE for its levels table; each
        candidate row is then validated (companion bits) and leveled by
        an exact mirror of evaluate_rows in O(t) dict/bit operations,
        instead of a full O(m x cost) replay per candidate.  Survivors
        are yielded WITHOUT levels, so iter_build's matches() still runs
        the independent semantic replay -- the guard chain is unchanged.
        """
        from fronts.cellmap.model import valid_row

        base_rows = residual["rows"]
        integer_values = (None if self._integer_values is None
                          else self._integer_values[:m])
        # one replay per residual: levels table of the prefix network
        rep = c.replay_candidate(
            self.a[:m - 1], {"rows": base_rows},
            source="equality_residual_levels",
            include_levels=True, raw=True,
            _integer_values=(None if integer_values is None
                             else integer_values[:m - 1]))
        levels = rep["levels"]
        base_outputs = rep["outputs"]
        base_cost = rep["cost"]
        a = self.a
        last = m - 1
        top = a[last]
        for ys in combinations(range(1, last), t):
            row = (1 << last) | 1
            for y in ys:
                row |= 1 << y
            self.attachment_candidates += 1
            if not valid_row(base_rows, last, row):
                continue
            sources = (0,) + ys + (last,)
            cur = {last: top}
            for k in range(len(sources) - 2, -1, -1):
                y, ell = sources[k], sources[k + 1]
                cur[y] = 1 + max(cur[ell], levels[ell - 1][y])
            new_out = cur[0]
            cost = base_cost + row.bit_count() - 1
            outputs = base_outputs + [new_out]
            yield {"cost": cost, "size": cost, "rows": base_rows + (row,),
                   "cells": None, "outputs": outputs,
                   "delay": max(outputs), "source": "equality_row_attachment"}

    def iter_build(self, m: int, state, d):
        """Enumerate recovered witnesses with finite residual backtracking.

        Membership in a residual spectral family does not imply that *every*
        network in that family admits the required attachment.  Consequently
        recovery must not stop at the first residual witness.  The enumeration
        is finite (width decreases and each row has finitely many choices), but
        no polynomial bound is claimed for the number of alternatives.
        """
        d = c.F(d)
        if not self.mem(m, state, d):
            return
        if m == 1:
            yield c.replay_candidate(self.a[:1], set(),
                                     source="equality_width_one")
            return

        seen = set()
        for transition in self.transitions(m, state, d):
            if not transition["guard"]:
                continue
            residual_state = transition["residual"]
            if residual_state is None:
                candidates = (c.ripple_witness(self.a[:m]),)
            else:
                residual_d = transition["residual_d"]
                if not self.mem(m - 1, residual_state, residual_d):
                    continue
                residuals = self.iter_build(m - 1, residual_state, residual_d)
                candidates = (
                    candidate
                    for residual in residuals
                    for candidate in self._attachments(
                        residual, m, transition["parent_t"])
                )
            for candidate in candidates:
                if candidate["rows"] in seen:
                    continue
                if not self.matches(m, state, d, candidate):
                    continue
                seen.add(candidate["rows"])
                candidate["source"] = (
                    "equality_spectral_backpointer:" + transition["branch"])
                yield candidate

    def build(self, m: int, state, d):
        """Recover one network, accepting only replayed semantic matches."""
        d = c.F(d)
        key = (m, state, d)
        if key in self._build_memo:
            return self._build_memo[key]
        if not self.mem(m, state, d):
            raise ValueError(f"Cannot build an empty spectral state: {key}")
        for witness in self.iter_build(m, state, d):
            self._build_memo[key] = witness
            return witness
        raise RuntimeError(
            f"No replayed witness recovered for accepted state {key}; "
            "the recovery implementation must not silently drop this branch")

    def stats(self):
        return {
            "membership_calls": self.membership_calls,
            "memoized_states": len(self._memo),
            "true_states": sum(self._memo.values()),
            "branch_checks": self.branch_checks,
            "attachment_candidates": self.attachment_candidates,
            "memoized_build_results": len(self._build_memo),
            "algorithm": "direct_memoized_spectral_recursion",
            "polynomial_worst_case_claimed": False,
        }


def compute_equality_zone(arrivals, with_witnesses: bool = True,
                          automaton: Optional[EqualityZoneAutomaton] = None):
    """Compute C_max and D_eq by monotone binary search on integer size.

    For N>=2 the zonal theorem gives N-1 <= C_max <= 2N-3.  Membership is
    monotone on this interval.  With witnesses enabled, the maximum-size network
    and every one-cell deletion down to ripple are independently replayed.
    """
    a = c._profile(arrivals)
    n = len(a)
    dp = automaton or EqualityZoneAutomaton(a)
    f = c.snir_parameters(a)["f"]
    if n == 1:
        start = c.replay_candidate(a, set(), source="equality_width_one")
        return {"D_eq": a[0], "C_max": 0, "f": f,
                "D_ripple": a[0], "chain": [start], "automaton": dp,
                "stats": dp.stats(), "complete_zone": True}

    low, high = n - 1, 2 * n - 3
    best = None
    while low <= high:
        middle = (low + high) // 2
        if dp.mem(n, D_STATE, f - middle):
            best = middle
            low = middle + 1
        else:
            high = middle - 1
    if best is None:
        raise RuntimeError("Ripple endpoint was not accepted by the spectral recursion")
    d_eq = f - best
    if not dp.mem(n, D_STATE, d_eq):
        raise RuntimeError("Binary search returned an unaccepted D_eq")

    chain = []
    if with_witnesses:
        start = dp.build(n, D_STATE, d_eq)
        if start["cost"] != best or start["delay"] != d_eq \
                or start["cost"] + start["delay"] != f:
            raise RuntimeError("Recovered D_eq witness disagrees with replay")
        chain = c.build_equality_suffix(a, start)
        if chain[0]["cost"] != best or chain[-1]["cost"] != n - 1:
            raise RuntimeError("Full equality chain has incorrect endpoints")
        if len(chain) != best - n + 2:
            raise RuntimeError("Full equality chain is not a complete lattice")

    return {"D_eq": d_eq, "C_max": best, "f": f,
            "D_ripple": c.ripple_delay(a), "chain": chain,
            "automaton": dp, "stats": dp.stats(), "complete_zone": True}


def query_equality_zone(zone, D, exact: bool):
    """Query a computed full zone; intermediate exact delays stay unresolved."""
    if not zone.get("complete_zone") or not zone.get("chain"):
        raise ValueError("A full witness-backed equality zone is required")
    # Use the public suffix query for indexing, then strengthen its certificate.
    # The profile is recovered from the automaton to avoid storing a second copy.
    a = zone["automaton"].a if "automaton" in zone else None
    if a is None:
        raise ValueError("Zone must retain its exact arrival profile")
    answer = c.zonal_query_from_suffix(a, D, exact, zone["chain"])
    answer["D_eq"] = zone["D_eq"]
    answer["C_max"] = zone["C_max"]
    answer["complete_zone"] = True
    if answer["status"] == "size_optimal":
        answer["certificate"] = (
            "full_equality_lattice" if exact else "full_equality_budget_zone")
    return answer
