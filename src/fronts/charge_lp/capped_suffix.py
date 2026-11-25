"""Capped-suffix pair aggregation: relation and per-tree vector-signature DP.

Implements the FIXED design from colleague note 03 (revision 1): the
joint interval DP J_h was RETRACTED (cross-child rows are missed when the
parents' splits differ), and separation is built from per-tree signature
tables instead.  For a fixed row set V (|V| = r) and cap h:

  signature of a subtree on [a,b]: alpha = (alpha_v)_{v in V}, where
  alpha_v is the capped (<= h elements) suffix of the row-v chain, empty
  outside the interval support;

  F_x^{V,h}[a,b,d,alpha] -- min weight of a subtree on [a,b] rooted at
  absolute depth d with signature alpha (spec sec. 7);

  A_x(alpha) = F_x^{V,h}[0,x,0,alpha];

  H_sf^{p,q,V,h} = min { A_p(alpha) + A_q(beta) :
      alpha,beta compatible on every v in V }.

Complexity for fixed (V,h): O(N^{r*h+4} + r*N^{2*r*h}) time,
O(N^{r*h+3}) memory; r=h=1 gives O(N^5)/O(N^4).  For V != V_all or h < N
the formulation is LOSSY: a separated pair may conflict outside the
abstraction and is never a CellMap witness.  Exact source compatibility
is recovered only at V = V_all, h = N.
"""
from __future__ import annotations

from fractions import Fraction


# ---------------------------------------------------------------- relation
def tree_chains(tree):
    """Right chains of a prefix tree: row v -> sorted tuple of left
    endpoints of its cells (u, v)."""
    rows = {}
    for (u, v) in tree:
        rows.setdefault(v, []).append(u)
    return {v: tuple(sorted(us)) for v, us in rows.items()}


def tree_signature(tree, V, h):
    """Signature of a full tree on [0,x] restricted to rows V."""
    chains = tree_chains(tree)
    return tuple(capped_suffix(chains.get(v, ()), h) for v in V)


def capped_suffix(chain, h):
    return tuple(chain[-h:])


def capped_compatible(chain_c, chain_d, h):
    c = capped_suffix(chain_c, h)
    d = capped_suffix(chain_d, h)
    m = min(len(c), len(d))
    if m == 0:
        return True
    return c[-m:] == d[-m:]


def all_row_compatible(tree_t, tree_s, h, V=None):
    ct, cs = tree_chains(tree_t), tree_chains(tree_s)
    rows = set(ct) | set(cs) if V is None else set(V)
    for v in rows:
        if not capped_compatible(ct.get(v, ()), cs.get(v, ()), h):
            return False
    return True


def compose_root_suffix(a, b, k, gamma, h):
    """Capped root suffix of a tree on [a,b] whose right child starts at
    k and has capped root suffix gamma (k < b => gamma nonempty)."""
    if k == b:
        return (a,)
    if len(gamma) < h:
        return (a,) + tuple(gamma)
    return tuple(gamma)


def inverse_root_suffixes(a, k, alpha, h, right_is_leaf):
    if right_is_leaf:
        return [()] if alpha == (a,) else []
    out = []
    if alpha and alpha[0] == a and len(alpha) <= h:
        out.append(tuple(alpha[1:]))
    if len(alpha) == h:
        out.append(tuple(alpha))
    return [g for g in out if g or right_is_leaf]


# --------------------------------------------------------- vector-signature DP
def _parent_signature(u, v, k, lsig, rsig, V, h):
    """Parent signature mapping to (lsig, rsig) under split k, or None if
    the split is inadmissible for the signature (spec sec. 7 logic)."""
    nV = len(V)
    if k == v:
        if any(rsig):
            return None
        alpha = []
        for i, vv in enumerate(V):
            if vv < k:
                alpha.append(lsig[i])
            elif vv == v:
                alpha.append((u,))
            else:
                if lsig[i]:
                    return None
                alpha.append(())
        return tuple(alpha)
    alpha = []
    for i, vv in enumerate(V):
        if vv < k:
            alpha.append(lsig[i])
        elif vv == k:
            alpha.append(())
        elif vv > v:
            if rsig[i] or lsig[i]:
                return None
            alpha.append(())
        else:                      # k < vv <= v
            alpha.append(rsig[i])
    if v in V:
        i = V.index(v)
        gamma = rsig[i]
        if not gamma:
            return None            # nonleaf right child: nonempty chain
        if gamma[0] < k or gamma[-1] >= v:
            return None
        s = compose_root_suffix(u, v, k, gamma, h)
        if s[0] == u:
            child = s[1:]
        elif len(s) == h and s[0] > u:
            child = s
        else:
            return None
        if compose_root_suffix(u, v, k, child, h) != s:
            return None
        alpha[i] = s
    return tuple(alpha)


def vector_dp(arrivals, D, x, weights, V, h, pin=None):
    """F_x^{V,h}: signature DP for one output.  Returns (A, back) where
    A maps signature -> min cost for the full output tree on [0,x] rooted
    at depth 0, and back maps state keys (u,v,d,sig) to (k,left_key,
    right_key) or None for leaves.  Exact Fraction arithmetic."""
    a = tuple(Fraction(v) for v in arrivals)
    D = Fraction(D)
    V = tuple(sorted(V))
    nV = len(V)
    min_a = [None] * (x + 1)
    m = None
    for i in range(x + 1):
        m = a[i] if m is None or a[i] < m else m
        min_a[i] = m
    maxd = int(D - min_a[x]) if D >= min_a[x] else -1
    if maxd < 0:
        return {}, {}

    def feasible_leaf(u, d):
        if pin is not None and u == pin[0]:
            return d == pin[1]
        return a[u] + d <= D

    F = {}
    back = {}
    idx = {}
    for u in range(x + 1):
        for d in range(maxd + 1):
            if feasible_leaf(u, d):
                key = (u, u, d, ((),) * nV)
                F[key] = Fraction(0)
                back[key] = None
                idx.setdefault((u, u, d), []).append(key)
    for length in range(2, x + 2):
        for u in range(0, x - length + 2):
            v = u + length - 1
            w = weights.get((x, (u, v)), Fraction(0))
            for d in range(maxd + 1):
                if d + 1 > maxd:
                    break
                for k in range(u + 1, v + 1):
                    for lkey in idx.get((u, k - 1, d + 1), []):
                        lsig = lkey[3]
                        for rkey in idx.get((k, v, d + 1), []):
                            rsig = rkey[3]
                            alpha = _parent_signature(u, v, k, lsig,
                                                      rsig, V, h)
                            if alpha is None:
                                continue
                            c = w + F[lkey] + F[rkey]
                            key = (u, v, d, alpha)
                            if key not in F or c < F[key]:
                                F[key] = c
                                back[key] = (k, lkey, rkey)
                                lst = idx.setdefault((u, v, d), [])
                                if key not in lst:
                                    lst.append(key)
    A = {}
    for key in idx.get((0, x, 0), []):
        A[key[3]] = F[key]
    return A, back


def rebuild_tree(key, back):
    """Reconstruct the attaining tree (frozenset of cells) from the
    vector-DP backpointers."""
    bp = back.get(key)
    if bp is None:
        return frozenset()
    k, lkey, rkey = bp
    return (rebuild_tree(lkey, back) | rebuild_tree(rkey, back)
            | {(key[0], key[1])})


def pair_min(Ap, Aq, V, h):
    """H_sf^{p,q,V,h} = min over V-compatible signature pairs."""
    V = tuple(sorted(V))
    best = None
    arg = None
    for sa, ca in Ap.items():
        for sb, cb in Aq.items():
            if all(capped_compatible(sa[i], sb[i], h)
                   for i in range(len(V))):
                c = ca + cb
                if best is None or c < best:
                    best = c
                    arg = (sa, sb)
    return best, arg


# ------------------------------------------------- exact/prefix pair index
def _prefixes(s, proper=False):
    stop = len(s) if proper else len(s) + 1
    return [tuple(s[:i]) for i in range(stop)]


def _index_choices(beta):
    choices = []
    for s in beta:
        rev = tuple(reversed(s))
        choices.append([("E", rev)]
                       + [("P", p) for p in _prefixes(rev, proper=True)])
    return choices


def _query_choices(alpha):
    choices = []
    for s in alpha:
        rev = tuple(reversed(s))
        choices.append([("P", rev)]
                       + [("E", p) for p in _prefixes(rev)])
    return choices


def build_pair_index(Aq):
    """Index the q-side full-output signature table (spec sec. 8)."""
    from itertools import product
    index = {}
    for beta, value in Aq.items():
        for key in product(*_index_choices(beta)):
            old = index.get(key)
            if old is None or value < old[0]:
                index[key] = (value, beta)
    return index


def indexed_pair_min(Ap, index):
    """H_sf via the exact/prefix index; equals pair_min(Ap, Aq, V, h)."""
    from itertools import product
    best = None
    for alpha, ap_value in Ap.items():
        for key in product(*_query_choices(alpha)):
            item = index.get(key)
            if item is None:
                continue
            aq_value, beta = item
            value = ap_value + aq_value
            if best is None or value < best[0]:
                best = (value, alpha, beta)
    return best
