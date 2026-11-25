"""Bitset spectrum DP (word-RAM fast core).

Implements the A-formulation: A_{i,j} = set of root levels of all
ordered full binary trees on [i,j], with the tail identity

    {max(u,w) : u in A, w in B}
      = (A cap [min B, inf)) union (B cap [min A, inf)),

stored as bitsets: one bitvector per fractional class of the profile
(level a_v + d = base_c + (offset_v + d); "+1" is a bit shift inside the
class, "tail from t" is a mask, union is OR). O(N^2) states (no critical
index), O(N^3) merges of O(K*ceil(W/64)) words.

Witness recovery uses the saturated-caps oracle (H/E DP): for a target
D, caps b_v = floor(D - a_v); a tree with d_v <= b_v and a resonant leaf
(v with D - a_v integer) at its cap has root level exactly D.

Cross-validated against the critical-spectrum implementation
(spectrum.critical_dp.Spectrum) in tests.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

_MASK64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def _ceil_frac(x: Fraction) -> int:
    return -((-x.numerator) // x.denominator)


def _shl1(bits: np.ndarray) -> np.ndarray:
    """Shift every class vector left by one bit (level + 1)."""
    out = bits << np.uint64(1)
    carry = (bits >> np.uint64(63)) & np.uint64(1)
    out[:, 1:] |= carry[:, :-1]
    return out & _MASK64


class BitsetSpectrum:
    """Exact spectrum via the bitset A-DP."""

    def __init__(self, arrivals, keep_prefixes: bool = False):
        a = [Fraction(x) for x in arrivals]
        self.n = n = len(a)
        bases = sorted({x - (x.numerator // x.denominator) for x in a})
        bidx = {b: k for k, b in enumerate(bases)}
        self.base = bases
        self.cls = [bidx[x - (x.numerator // x.denominator)] for x in a]
        self.off = [int(x - self.cls_base(self.cls[v]))
                    for v, x in enumerate(a)]
        K = len(bases)
        W = max(self.off) + n + 2
        words = (W + 63) // 64
        self.W, self.words = W, words
        # tail_masks[t] = bitvector with bits >= t set
        self._tail = np.zeros((W + 1, words), dtype=np.uint64)
        for t in range(W + 1):
            idx, rem = divmod(t, 64)
            v = np.zeros(words, dtype=np.uint64)
            if idx < words:
                v[idx] = np.uint64(_MASK64 << np.uint64(rem)) & _MASK64 \
                    if rem else _MASK64
                v[idx + 1:] = _MASK64
            self._tail[t] = v

        # table[(i,j)] -> (K, words) bitset; m[(i,j)] -> Fraction min level
        self.table = {}
        self.m = {}
        for i in range(n):
            bits = np.zeros((K, words), dtype=np.uint64)
            bits[self.cls[i], self.off[i] // 64] |= \
                np.uint64(1) << np.uint64(self.off[i] % 64)
            self.table[(i, i)] = bits
            self.m[(i, i)] = a[i]
        for length in range(2, n + 1):
            for i in range(n - length + 1):
                j = i + length - 1
                acc = np.zeros((K, words), dtype=np.uint64)
                for k in range(i, j):
                    mL, mR = self.m[(i, k)], self.m[(k + 1, j)]
                    # mask the SHIFTED sets: threshold is m+1 inside the
                    # class offset space (ceil(m - b) + 1)
                    n0L = [min(W, max(0, _ceil_frac(mR - b) + 1))
                           for b in bases]
                    n0R = [min(W, max(0, _ceil_frac(mL - b) + 1))
                           for b in bases]
                    acc |= (_shl1(self.table[(i, k)])
                            & self._tail[n0L]) | \
                           (_shl1(self.table[(k + 1, j)])
                            & self._tail[n0R])
                self.table[(i, j)] = acc
                self.m[(i, j)] = self._min_level(acc)
        full = self.table[(0, n - 1)]
        self.d_min = self.m[(0, n - 1)]
        self.spectrum = sorted(self._levels(full))
        if keep_prefixes:
            self.prefix_spectra = [sorted(self._levels(self.table[(0, y)]))
                                   for y in range(n)]

    def cls_base(self, c: int) -> Fraction:
        return self.base[c]

    def _levels(self, bits) -> set[Fraction]:
        out = set()
        nz = np.nonzero(bits)
        for c, w in zip(*nz):
            word = int(bits[c, w])
            n0 = w * 64
            while word:
                b = (word & -word).bit_length() - 1
                out.add(self.base[c] + (n0 + b))
                word &= word - 1
        return out

    def _min_level(self, bits) -> Fraction:
        best = None
        for c in range(bits.shape[0]):
            row = bits[c]
            nz = np.nonzero(row)[0]
            if len(nz):
                w = int(nz[0])
                b = (int(row[w]) & -int(row[w])).bit_length() - 1
                lvl = self.base[c] + (w * 64 + b)
                if best is None or lvl < best:
                    best = lvl
        return best

    # ---------------- witness oracle (saturated caps) --------------------
    # Direct memoized DFS over (i, j, absolute root depth d):
    #   feas(i,j,d): tree on [i,j] with every leaf depth <= its cap,
    #     subtree root placed at absolute depth d;
    #   sat(i,j,d):  ... and some resonant leaf sits exactly at its cap.
    # Answer for target D: sat(0, N-1, 0). The full tree's root is at
    # depth 0, so a resonant leaf at cap has absolute depth b_l and the
    # root level is exactly D.

    def witness(self, D):
        """Recover a full tree T on [0,N-1] with D_T(a) == D."""
        if D not in set(self.spectrum):
            raise ValueError(f"{D} not in spectrum")
        a = [self.base[self.cls[v]] + self.off[v] for v in range(self.n)]
        D = Fraction(D)
        b = [(D - x).numerator // (D - x).denominator for x in a]
        res = frozenset(v for v in range(self.n)
                        if (D - a[v]).denominator == 1)
        n = self.n
        memo_f = {}
        memo_s = {}

        def feas(i, j, d):
            key = (i, j, d)
            if key in memo_f:
                return memo_f[key]
            if i == j:
                out = d <= b[i]
            else:
                out = False
                for k in range(i, j):
                    if feas(i, k, d + 1) and feas(k + 1, j, d + 1):
                        out = True
                        break
            memo_f[key] = out
            return out

        def sat(i, j, d):
            key = (i, j, d)
            if key in memo_s:
                return memo_s[key]
            if i == j:
                out = i in res and d == b[i]
            else:
                out = False
                for k in range(i, j):
                    if (sat(i, k, d + 1) and feas(k + 1, j, d + 1)) or \
                       (feas(i, k, d + 1) and sat(k + 1, j, d + 1)):
                        out = True
                        break
            memo_s[key] = out
            return out

        if not sat(0, n - 1, 0):
            raise AssertionError("spectrum/oracle inconsistency")

        def build(i, j, d, need_sat):
            if i == j:
                return ("leaf", i)
            for k in range(i, j):
                if need_sat:
                    if sat(i, k, d + 1) and feas(k + 1, j, d + 1):
                        return ("node", build(i, k, d + 1, True),
                                build(k + 1, j, d + 1, False))
                    if feas(i, k, d + 1) and sat(k + 1, j, d + 1):
                        return ("node", build(i, k, d + 1, False),
                                build(k + 1, j, d + 1, True))
                else:
                    if feas(i, k, d + 1) and feas(k + 1, j, d + 1):
                        return ("node", build(i, k, d + 1, False),
                                build(k + 1, j, d + 1, False))
            raise AssertionError("build/solve inconsistency")

        return build(0, n - 1, 0, True)


def tree_cells(t):
    """Cells (u, v) of a bracket tree's internal nodes."""
    cells = []

    def rec(node, lo):
        if node[0] == "leaf":
            return lo
        mid = rec(node[1], lo)
        hi = rec(node[2], mid + 1)
        cells.append((lo, hi))
        return hi
    rec(t, 0)
    return cells


def pruning_closure_rows(n: int, tree):
    """Rows-format network M_T^pr (union of prunes of one full tree)."""
    def prune(node, x):
        if node[0] == "leaf":
            return node if node[1] <= x else None
        l = prune(node[1], x)
        r = prune(node[2], x)
        if l is None and r is None:
            return None
        if l is None:
            return r
        if r is None:
            return l
        return ("node", l, r)

    rows = [(1 << x) | 1 for x in range(n)]
    for x in range(1, n):
        p = prune(tree, x)
        if p is not None:
            for (u, v) in tree_cells(p):
                rows[v] |= 1 << u
    return rows
