"""Exact delay spectrum via the critical-tree recurrence (paper Sec. II).

Over exact Fraction levels:
  G(u,v)   -- minimum root level of a tree on [u, v];
  C_v(i,j) -- set of root levels of trees on [i, j] at which input v is
              critical.

Recurrences (paper Thm. 1-2):
  G(u,u) = a_u;  G(u,v) = 1 + min_z max(G(u,z-1), G(z,v)).
  D in C_v(i,j) iff for some split z: the child containing v has level D-1
  in its C-set and the other child has minimum level <= D-1.

Back pointers store, for every entry, one realizing split so that a network
witness (union of output trees, as sets of cells (u, v)) can be recovered
for every achievable delay (paper Thm. 2, "Back pointers recover a network
witness for every element").
"""
from __future__ import annotations

from fractions import Fraction

from fronts.cellmap.model import F, tree_to_rows, evaluate_rows


def g_table(a):
    """Minimum-level DP with back pointers.

    Returns (G, gbp): G(u,v) callable; gbp[u][v] = (z, level_left,
    level_right) realizing G(u,v) = 1 + max(...).
    """
    a = tuple(F(x) for x in a)
    n = len(a)
    G = [[None] * n for _ in range(n)]
    gbp = [[None] * n for _ in range(n)]
    for u in range(n):
        G[u][u] = a[u]
    for length in range(2, n + 1):
        for u in range(n - length + 1):
            v = u + length - 1
            best = None
            best_z = None
            for z in range(u + 1, v + 1):
                cand = 1 + max(G[u][z - 1], G[z][v])
                if best is None or cand < best:
                    best = cand
                    best_z = z
            G[u][v] = best
            gbp[u][v] = (best_z, G[u][best_z - 1], G[best_z][v])
    return lambda u, v: G[u][v], gbp


def recover_min_tree(u: int, v: int, gbp) -> set[tuple[int, int]]:
    """A minimum-level tree on [u, v] as a set of cells (intervals)."""
    if u == v:
        return set()
    z, _, _ = gbp[u][v]
    return ({(u, v)}
            | recover_min_tree(u, z - 1, gbp)
            | recover_min_tree(z, v, gbp))


class Spectrum:
    """Full achievable-delay spectrum with witness recovery."""

    def __init__(self, arrivals):
        self.a = tuple(F(x) for x in arrivals)
        self.n = len(self.a)
        self.G, self.gbp = g_table(self.a)
        self.d_min = self.G(0, self.n - 1)
        self._compute_critical()
        self.spectrum = self._collect()

    # ---------- critical spectra ----------

    def _compute_critical(self):
        a, n = self.a, self.n
        # C[v][i][j]: frozenset of levels; cbp[v][i][j]: level -> choice.
        # choice = (z, in_left, d_own, d_other): split z; if in_left, the
        # critical child is [i, z-1] with level d_own in C_v(i, z-1) and the
        # right child gets a minimum tree of level d_other = G(z, j) <= D-1;
        # mirrored for the right child.
        C = {}
        cbp = {}
        for v in range(n):
            tab = [[frozenset() for _ in range(n)] for _ in range(n)]
            btab = [[{} for _ in range(n)] for _ in range(n)]
            tab[v][v] = frozenset({a[v]})
            C[v] = tab
            cbp[v] = btab
        G = self.G
        for length in range(2, n + 1):
            for i in range(n - length + 1):
                j = i + length - 1
                for v in range(i, j + 1):
                    vals = {}
                    for z in range(i, j):
                        if v <= z:
                            other = G(z + 1, j)
                            for d in C[v][i][z]:
                                if d >= other:
                                    vals.setdefault(d + 1, (z, True, d, other))
                        else:
                            other = G(i, z)
                            for d in C[v][z + 1][j]:
                                if d >= other:
                                    vals.setdefault(d + 1, (z, False, d, other))
                    C[v][i][j] = frozenset(vals)
                    cbp[v][i][j] = vals
        self.C = C
        self.cbp = cbp

    def _collect(self):
        spec = set()
        for v in range(self.n):
            for y in range(v, self.n):
                for D in self.C[v][0][y]:
                    if D >= self.d_min:
                        spec.add(D)
        return sorted(spec)

    # ---------- witness recovery ----------

    def recover_critical_tree(self, v, i, j, D) -> set[tuple[int, int]]:
        """Tree on [i, j] with root level D and input v critical."""
        if i == j:
            assert D == self.a[v] and v == i
            return set()
        z, in_left, d_own, d_other = self.cbp[v][i][j][D]
        if in_left:
            own = self.recover_critical_tree(v, i, z, d_own)
            other = recover_min_tree(z + 1, j, self.gbp)
        else:
            own = self.recover_critical_tree(v, z + 1, j, d_own)
            other = recover_min_tree(i, z, self.gbp)
        return {(i, j)} | own | other

    def witness_candidates(self, D):
        """Candidate networks for delay exactly D, newest first.

        Construction (paper Thm. 2): a critical tree T on [0, y] with root
        level D (input v critical), pruned to the smaller outputs, with
        minimum-delay trees for the larger outputs. NOTE: adding cells to a
        network can reroute level recurrences in both directions, so a
        candidate's delay is established only by exact evaluation; callers
        must verify delay == D (see ``witness``).
        """
        n = self.n
        cands = []
        for v in range(n):
            for y in range(v, n):
                if D not in self.C[v][0][y]:
                    continue
                T = self.recover_critical_tree(v, 0, y, D)
                prune = [{(u, vv) for (u, vv) in T if vv <= x}
                         for x in range(n)]
                tail = [recover_min_tree(0, x, self.gbp)
                        if x > y else prune[x] for x in range(n)]
                cands.append(tree_to_rows(n, tail))
        return cands

    def witness(self, D):
        """A network (rows) attaining delay exactly D.

        Tries the critical-tree construction candidates, each verified by
        exact evaluation. Raises ValueError if D is not achievable and
        RuntimeError if no candidate verifies (callers should then use the
        finite complete search, see exact_front).
        """
        if D not in set(self.spectrum):
            raise ValueError(f"delay {D} not achievable")
        for rows in self.witness_candidates(D):
            cost, outputs, _ = evaluate_rows(rows, self.a)
            if max(outputs) == D:
                return rows
        raise RuntimeError(
            f"construction candidates failed verification for D={D}; "
            f"use the complete fallback search")
