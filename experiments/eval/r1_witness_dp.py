"""Полиномиальный DP поиска свидетеля r=1 (теордокумент §6.8–6.10,
исправленные фильтры 2026-11-30).

Семейство (A), canonical (§6.8): интервальный DP по summary
    sigma = (D, m, ell, gamma, theta, E)
D, theta, E -- tagged-пары (level, tag); m -- минимальный первичный вклад
листа; ell = d_T(0); max(P+gamma, theta) -- максимум непоследних выходов
правого блока с входом P.  Корневой фильтр (A):
    D.level == H, E == (H,1), ell == 2N-2-(C+1)      (m -- диагностика)

Семейство (B), one-cell (§6.9): для тройного индекса (x, y, z), q = y-1:
symbolic-формы F(alpha,beta,kappa): A(P,X) = max{P+alpha, X+beta, kappa};
аннотации Fhat,Ghat,Ehat,Vhat^q,What^q; структурные фильтры (запрещённые
интервалы, двухбитовая маска требуемых вершин); корневой фильтр (B):
    D.level == H, ell == 2N-2-C, маска полна,
    max{O'_x + g, Theta} == (H,1),  O'_x = max{A+2, B+2, Q+1},
Q = What (константа), g/Theta -- коэффициенты beta/kappa корневого Ê.
Фильтров по m, E и последней пометке нет.

Backpointers восстанавливают дерево; свидеть проверяется прямым replay.

Differential tests (задание §3.2): формы против прямого вычисления;
sigma против tagged replay; Vhat/What/Ehat через replay с подменой выхода
row x; acceptance/rejection против полного перебора CellMap; регрессионный
контрпример b=(0,0,0,0), chi={2}, H=3.

Отладка только на малых N (<=6).  Тяжёлые прогоны -- по явной команде.
"""
from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments")

from fronts.cellmap.model import evaluate_rows, tree_to_rows
from fronts.thresholds import e_min, equality_zone

BOT = None  # ⊥


def tadd(pair, k):
    return None if pair is None else (pair[0] + k, pair[1])


def tmax(*pairs):
    vals = [p for p in pairs if p is not None]
    return max(vals) if vals else None


def imax(*vals):
    vs = [v for v in vals if v is not None]
    return max(vs) if vs else None


# ------------------------------------------------------------------ forms

class Form:
    """F(alpha,beta,kappa): A(P,X) = max{P+alpha, X+beta, kappa}."""

    __slots__ = ("alpha", "beta", "kappa")

    def __init__(self, alpha, beta, kappa):
        self.alpha = alpha          # int or None
        self.beta = beta            # int or None
        self.kappa = kappa          # tagged pair or None

    def key(self):
        return (self.alpha, self.beta, self.kappa)

    def __eq__(self, other):
        return self.key() == other.key()

    def __hash__(self):
        return hash(self.key())

    def __repr__(self):
        return f"F(a={self.alpha},b={self.beta},k={self.kappa})"

    def shift(self, k):
        return Form(
            None if self.alpha is None else self.alpha + k,
            None if self.beta is None else self.beta + k,
            tadd(self.kappa, k))

    def eval(self, P, X):
        return tmax(
            None if self.alpha is None else tadd(P, self.alpha),
            None if self.beta is None else tadd(X, self.beta),
            self.kappa)


def form_max(*forms):
    """Покоординатный максимум; пустые коэффициенты опускаются."""
    fa = [f.alpha for f in forms if f is not None and f.alpha is not None]
    fb = [f.beta for f in forms if f is not None and f.beta is not None]
    fk = [f.kappa for f in forms if f is not None and f.kappa is not None]
    return Form(imax(*fa) if fa else None,
                imax(*fb) if fb else None,
                tmax(*fk) if fk else None)


def form_compose(A, B):
    """A∘B: замена P в A на форму B.

    F(a,b,k) ∘ F(a',b',k') = F(a'+a, max(b'+a, b), max(k'+a, k));
    слагаемые с ⊥ опускаются."""
    if A.alpha is None:
        return Form(None, A.beta, A.kappa)
    return Form(
        None if B.alpha is None else B.alpha + A.alpha,
        imax(None if B.beta is None else B.beta + A.alpha, A.beta),
        imax(None if B.kappa is None else tadd(B.kappa, A.alpha),
             A.kappa))


def const_form(pair):
    return Form(None, None, pair)


# ------------------------------------------------------------ tagged replay

def tagged_replay(rows, b, chi):
    """Пер-выходные tagged-пары с пометкой chi (set позиций)."""
    n = len(b)
    levels = []
    outs = []
    for x, row in enumerate(rows):
        srcs = [y for y in range(x + 1) if (row >> y) & 1]
        cur = {x: (b[x], 1 if x in chi else 0)}
        for k in range(len(srcs) - 2, -1, -1):
            y, z = srcs[k], srcs[k + 1]
            lz, tz = cur[z]
            lr, tr = levels[z - 1][y]
            if lz > lr:
                cur[y] = (lz + 1, tz)
            elif lr > lz:
                cur[y] = (lr + 1, tr)
            else:
                cur[y] = (lz + 1, tz | tr)
        levels.append(cur)
        outs.append(cur[0])
    return outs, levels


def tagged_replay_override(rows, b, chi, x, X):
    """Replay, где выход строки x принудительно равен X (для Ê-проверок):
    внутренние уровни строки x сохраняются, levels[x][0] и outs[x] = X."""
    n = len(b)
    levels = []
    outs = []
    for r, row in enumerate(rows):
        srcs = [y for y in range(r + 1) if (row >> y) & 1]
        cur = {r: (b[r], 1 if r in chi else 0)}
        for k in range(len(srcs) - 2, -1, -1):
            y, z = srcs[k], srcs[k + 1]
            lz, tz = cur[z]
            lr, tr = levels[z - 1][y]
            if lz > lr:
                cur[y] = (lz + 1, tz)
            elif lr > lz:
                cur[y] = (lr + 1, tr)
            else:
                cur[y] = (lz + 1, tz | tr)
        levels.append(cur)
        outs.append(cur[0])
    levels[x][0] = X
    outs[x] = X
    for r in range(x + 1, n):
        # пересчёт выходов, зависящих от строки x
        row = rows[r]
        srcs = [y for y in range(r + 1) if (row >> y) & 1]
        cur = dict(levels[r])
        for k in range(len(srcs) - 2, -1, -1):
            y, z = srcs[k], srcs[k + 1]
            lz, tz = cur[z]
            lr, tr = levels[z - 1][y]
            if lz > lr:
                cur[y] = (lz + 1, tz)
            elif lr > lz:
                cur[y] = (lr + 1, tr)
            else:
                cur[y] = (lz + 1, tz | tr)
        levels[r] = cur
        outs[r] = cur[0]
    return outs


def canonical_rows(cells, n):
    per_row = [set() for _ in range(n)]
    for u, v in cells:
        per_row[v].add((u, v))
    return tree_to_rows(n, per_row)


def tree_cells(t, lo, hi, acc):
    if t is None:
        return
    k, L, R = t
    acc.add((lo, hi))
    tree_cells(L, lo, k - 1, acc)
    tree_cells(R, k, hi, acc)


# --------------------------------------------------------- (A) summary DP

# summary key: (D, m, ell, gamma, theta, E); backpointer: (k, lkey, rkey)
def sigma_leaf(v, b, chi_bits):
    bp = (b[v], (chi_bits >> v) & 1)
    return (bp, b[v], 0, None, None, bp)


def sigma_combine(sl, sr):
    Dl, ml, ll, gl, tl, El = sl
    Dr, mr, lr, gr, tr, Er = sr
    D = tadd(tmax(Dl, Dr), 1)
    m = 1 + min(ml, mr)
    ell = 1 + ll
    gamma = imax(gl, 1, None if gr is None else gr + 1)
    theta = tmax(tl, tadd(Dl, 1),
                 tadd(tadd(Dl, gr), 1) if gr is not None else None, tr)
    E = tmax(El, tadd(Dl, gr) if gr is not None else None, tr, D)
    return (D, m, ell, gamma, theta, E)


def dp_A(b, chi_bits, H, C, n):
    """Возвращает (states, root_accept_list). states[(lo,hi)]: key->bp."""
    states = {}
    for v in range(n):
        key = sigma_leaf(v, b, chi_bits)
        states[(v, v)] = {key: None}
    for length in range(2, n + 1):
        for lo in range(0, n - length + 1):
            hi = lo + length - 1
            acc = {}
            for k in range(lo + 1, hi + 1):
                for lk, lb in states[(lo, k - 1)].items():
                    for rk, rb in states[(k, hi)].items():
                        key = sigma_combine(lk, rk)
                        if key not in acc:
                            acc[key] = (k, lk, rk)
            states[(lo, hi)] = acc
    root = states[(0, n - 1)]
    accept = [key for key in root
              if key[0][0] == H and key[5] == (H, 1)
              and key[2] == 2 * n - 2 - (C + 1)]
    return states, accept


def recover_tree_A(states, key, lo, hi):
    bp = states[(lo, hi)][key]
    if bp is None:
        return None
    k, lk, rk = bp
    return (k, recover_tree_A(states, lk, lo, k - 1),
            recover_tree_A(states, rk, k, hi))


# ------------------------------------------------------------- (B) DP

# state key: (D, ell, Fhat, Ghat, Ehat, Vhat, What, mask)
def B_leaf(r, lo, hi, b, chi_bits, x, y, z):
    D = (b[r], (chi_bits >> r) & 1)
    if r == x:
        Fhat = Form(None, 0, None)          # Fhat = X  (X+0)
        Ehat = Form(None, 0, None)          # standalone-выход строки x = X
    else:
        Fhat = Form(1, None, tadd(D, 1))    # max(P+1, D+1)
        Ehat = const_form(D)
    if r == y - 1:
        Vhat = Fhat
        What = const_form(D)
    else:
        Vhat = What = None
    mask = 0
    if z < x and (lo, hi) == (z, x):
        mask |= 1
    if y < z - 1 and (lo, hi) == (y, z - 1):
        mask |= 2
    return (D, 0, Fhat, None, Ehat, Vhat, What, mask)


def B_combine(L, R, lo, k, hi, x, y, z):
    (Dl, elll, Fl, Gl, El, Vl, Wl, ml) = L
    (Dr, ellr, Fr, Gr, Er, Vr, Wr, mr) = R
    D = tadd(tmax(Dl, Dr), 1)
    ell = 1 + elll
    if hi == x:
        Fhat = Form(None, 0, None)          # Fhat = X
    else:
        Fhat = Form(1, None, tadd(D, 1))
    Ghat = form_max(Gl, Fl, form_compose(Gr, Fl) if Gr is not None
                    and Fl is not None else None)
    Ehat = form_max(
        El,
        form_compose(Gr, const_form(Dl)) if Gr is not None else None,
        const_form(D))
    q = y - 1
    if q < lo or q > hi:
        Vhat = What = None
    elif q <= k - 1:
        Vhat, What = Vl, Wl
    else:
        if q == hi:
            Vhat = Fhat
            What = const_form(D)
        else:
            Vhat = form_compose(Vr, Fl) if Vr is not None else None
            What = form_compose(Vr, const_form(Dl)) if Vr is not None \
                else None
    mask = ml | mr
    if z < x and (lo, hi) == (z, x):
        mask |= 1
    if y < z - 1 and (lo, hi) == (y, z - 1):
        mask |= 2
    return (D, ell, Fhat, Ghat, Ehat, Vhat, What, mask)


def dp_B(b, chi_bits, H, C, n, x, y, z, target=None):
    """DP семейства (B) для фиксированного (x,y,z). q = y-1.
    H -- цель первичного уровня последнего выхода D_T;
    target -- требуемая итоговая tagged-пара (по умолчанию (H,1))."""
    forbidden = {(0, x)} | {(w, x) for w in range(1, z)}
    need = 0
    if z < x:
        need |= 1
    if y < z - 1:
        need |= 2
    states = {}
    for v in range(n):
        key = B_leaf(v, v, v, b, chi_bits, x, y, z)
        states[(v, v)] = {key: None}
    for length in range(2, n + 1):
        for lo in range(0, n - length + 1):
            hi = lo + length - 1
            acc = {}
            for k in range(lo + 1, hi + 1):
                if (lo, k - 1) in forbidden or (k, hi) in forbidden:
                    continue
                for lk, lb in states[(lo, k - 1)].items():
                    for rk, rb in states[(k, hi)].items():
                        key = B_combine(lk, rk, lo, k, hi, x, y, z)
                        if key not in acc:
                            acc[key] = (k, lk, rk)
            states[(lo, hi)] = acc
    root = states[(0, n - 1)]
    accept = []
    for key in root:
        D, ell, Fhat, Ghat, Ehat, Vhat, What, mask = key
        if D[0] != H or ell != 2 * n - 2 - C or (mask & need) != need:
            continue
        if Ehat.alpha is not None:
            continue
        g, Theta = Ehat.beta, Ehat.kappa
        A = _required_D(states, root[key], b, chi_bits, z, x, 1) \
            if z < x else (b[x], (chi_bits >> x) & 1)
        Bv = _required_D(states, root[key], b, chi_bits, y, z - 1, 2) \
            if y < z - 1 else (b[y], (chi_bits >> y) & 1)
        if What is None or What.alpha is not None \
                or What.beta is not None:
            continue
        Q = What.kappa
        # O'_x = 1 + max(1+max(A,B), Q) -- двухшаговая lexmax-свёртка;
        # плоская формула max{A+2,B+2,Q+1} неверна для пометок при tie
        # (A+2 на уровне выше Q+1 глушит пометку Q: (2,0) вместо (2,1)).
        cell = tadd(tmax(A, Bv), 1)
        Op = tadd(tmax(cell, Q), 1)
        val = tmax(tadd(Op, g) if g is not None else None, Theta)
        if val == (target if target is not None else (H, 1)):
            accept.append(key)
    return states, accept, need


def _required_D(states, bp, b, chi_bits, lo, hi, bit):
    """D требуемого поддерева с интервалом [lo,hi] по backpointer-цепочке."""
    # подняться от корня к поддереву с интервалом [lo,hi]
    def walk(bpc, l, h):
        if (l, h) == (lo, hi):
            # найти ключ: перебираем состояния интервала
            for key in states[(l, h)]:
                if states[(l, h)][key] == bpc or bpc is None:
                    return key[0]
            raise AssertionError("state not found")
        k, lk, rk = bpc
        if lo >= k:
            return walk(states[(k, h)][rk], k, h)
        return walk(states[(l, k - 1)][lk], l, k - 1)
    return walk(bp, 0, len(b) - 1)


def recover_tree_B(states, key, lo, hi):
    bp = states[(lo, hi)][key]
    if bp is None:
        return None
    k, lk, rk = bp
    return (k, recover_tree_B(states, lk, lo, k - 1),
            recover_tree_B(states, rk, k, hi))


# --------------------------------------------------------- свидетели

def build_witness_A(b, chi_bits, H, C, n):
    states, accept = dp_A(b, chi_bits, H, C, n)
    if not accept:
        return None
    key = accept[0]
    tree = recover_tree_A(states, key, 0, n - 1)
    cells = set()
    tree_cells(tree, 0, n - 1, cells)
    rows = canonical_rows(cells, n)
    cost, outs, _ = evaluate_rows(list(rows), b)
    tg, _ = tagged_replay(rows, b, {v for v in range(n)
                                     if (chi_bits >> v) & 1})
    assert cost == C + 1 and outs[n - 1] == H and max(tg) == (H, 1), \
        "replay не подтвердил свидетеля (A)"
    return {"kind": "A", "rows": rows, "tree": tree}


def build_witness_B(b, chi_bits, H, C, n):
    for x in range(1, n - 1):            # лемма 5: x < N-1
        for z in range(2, x + 1):
            for y in range(1, z):
                states, accept, need = dp_B(b, chi_bits, H, C, n, x, y, z)
                if not accept:
                    continue
                key = accept[0]
                tree = recover_tree_B(states, key, 0, n - 1)
                cells = set()
                tree_cells(tree, 0, n - 1, cells)
                rows = canonical_rows(cells, n)
                rows2 = list(rows)
                rows2[x] |= 1 << y
                cost, outs, _ = evaluate_rows(rows2, b)
                tg, _ = tagged_replay(rows2, b,
                                      {v for v in range(n)
                                       if (chi_bits >> v) & 1})
                assert cost == C + 1 and max(tg) == (H, 1), \
                    "replay не подтвердил свидетеля (B)"
                return {"kind": "B", "rows": rows2, "tree": tree,
                        "cell": (x, y)}
    return None


def dp_r1_witness(b, chi_bits, H):
    """Полный поиск r=1: (A) затем (B). None <=> свидетеля нет (r >= 2)."""
    n = len(b)
    f = int(equality_zone(tuple(Fraction(v) for v in b),
                          with_witnesses=False)["f"])
    C = f - H
    w = build_witness_A(b, chi_bits, H, C, n)
    if w is not None:
        return w
    return build_witness_B(b, chi_bits, H, C, n)


# ---------------------------------------------------- §6.11/6.13: (r,k,g)

def build_witness_k(b, chi_bits, H, r, k, g):
    """Теорема 9, фиксированные (r,k,g): поиск свидетеля размера C+r
    с |X| = k и gap = g.  k in {0,1} (k=2 -- two-cell DP, §6.12)."""
    n = len(b)
    f = int(equality_zone(tuple(Fraction(v) for v in b),
                          with_witnesses=False)["f"])
    C = f - H
    dH = H - g
    if k == 0:
        states, accept = dp_A(b, chi_bits, dH, C + r - 1, n)
        # dp_A фильтрует ell == 2n-2-((C+r-1)+1) = 2n-2-(C+r) и E == (dH,1);
        # нужно E == (H,1) и D.level == H-g: переберём accept вручную
        root = states[(0, n - 1)]
        want_ell = 2 * n - 2 - (C + r)
        for key in root:
            D, m, ell, gamma, theta, E = key
            if D[0] == dH and E == (H, 1) and ell == want_ell:
                tree = recover_tree_A(states, key, 0, n - 1)
                cells = set()
                tree_cells(tree, 0, n - 1, cells)
                rows = canonical_rows(cells, n)
                cost, outs, _ = evaluate_rows(list(rows), b)
                tg, _ = tagged_replay(rows, b,
                                      {v for v in range(n)
                                       if (chi_bits >> v) & 1})
                if cost == C + r and max(tg) == (H, 1):
                    return {"kind": "A", "k": 0, "g": g, "r": r,
                            "rows": rows, "tree": tree}
        return None
    if k == 1:
        states_cache = {}
        for x in range(1, n - 1):
            for z in range(2, x + 1):
                for y in range(1, z):
                    states, accept, need = dp_B(b, chi_bits, dH,
                                                C + r - 1, n, x, y, z,
                                                target=(H, 1))
                    if not accept:
                        continue
                    key = accept[0]
                    tree = recover_tree_B(states, key, 0, n - 1)
                    cells = set()
                    tree_cells(tree, 0, n - 1, cells)
                    rows = canonical_rows(cells, n)
                    rows2 = list(rows)
                    rows2[x] |= 1 << y
                    cost, outs, _ = evaluate_rows(rows2, b)
                    tg, _ = tagged_replay(rows2, b,
                                          {v for v in range(n)
                                           if (chi_bits >> v) & 1})
                    if cost == C + r and max(tg) == (H, 1):
                        return {"kind": "B", "k": 1, "g": g, "r": r,
                                "rows": rows2, "tree": tree, "cell": (x, y)}
        return None
    return None   # k=2: two-cell DP (§6.12) -- отдельная реализация


def dp_k_witness(b, chi_bits, H, r):
    """Теорема 9: перебор k in {0,1,2} и 0<=g<=min(r-k,r-1).
    None <=> нет оптимума размера C+r с |X|<=2."""
    n = len(b)
    f = int(equality_zone(tuple(Fraction(v) for v in b),
                          with_witnesses=False)["f"])
    C = f - H
    for k in (0, 1, 2):
        if k > r:
            continue
        for g in range(0, min(r - k, r - 1) + 1):
            if k < 2:
                w = build_witness_k(b, chi_bits, H, r, k, g)
            else:
                w = build_witness_k2(b, chi_bits, H - g, C + r - 2, n,
                                     (H, 1))
            if w is not None:
                w["g"] = g
                w["r"] = r
                w["k"] = k
                return w
    return None


# ====================================================================
# §6.12: две дополнительные ячейки (Form2, два маркера, случаи I/II)

class Form2:
    """F(alpha,beta1,beta2,kappa)(P,X1,X2) =
    max{P+alpha, X1+beta1, X2+beta2, kappa}  (§6.12.3)."""

    __slots__ = ("alpha", "beta1", "beta2", "kappa")

    def __init__(self, alpha, beta1, beta2, kappa):
        self.alpha = alpha
        self.beta1 = beta1
        self.beta2 = beta2
        self.kappa = kappa

    def key(self):
        return (self.alpha, self.beta1, self.beta2, self.kappa)

    def __eq__(self, other):
        return self.key() == other.key()

    def __hash__(self):
        return hash(self.key())

    def __repr__(self):
        return (f"F2(a={self.alpha},b1={self.beta1},"
                f"b2={self.beta2},k={self.kappa})")

    def shift(self, k):
        return Form2(
            None if self.alpha is None else self.alpha + k,
            None if self.beta1 is None else self.beta1 + k,
            None if self.beta2 is None else self.beta2 + k,
            tadd(self.kappa, k))

    def eval(self, P, X1, X2):
        return tmax(
            None if self.alpha is None else tadd(P, self.alpha),
            None if self.beta1 is None else tadd(X1, self.beta1),
            None if self.beta2 is None else tadd(X2, self.beta2),
            self.kappa)


def form2_max(*forms):
    fa = [f.alpha for f in forms if f is not None and f.alpha is not None]
    f1 = [f.beta1 for f in forms if f is not None and f.beta1 is not None]
    f2 = [f.beta2 for f in forms if f is not None and f.beta2 is not None]
    fk = [f.kappa for f in forms if f is not None and f.kappa is not None]
    return Form2(imax(*fa) if fa else None,
                 imax(*f1) if f1 else None,
                 imax(*f2) if f2 else None,
                 tmax(*fk) if fk else None)


def form2_compose(A, B):
    """A∘B: замена P в A на форму B (формула 6.12.3)."""
    if A.alpha is None:
        return Form2(None, A.beta1, A.beta2, A.kappa)
    return Form2(
        None if B.alpha is None else B.alpha + A.alpha,
        imax(None if B.beta1 is None else B.beta1 + A.alpha, A.beta1),
        imax(None if B.beta2 is None else B.beta2 + A.alpha, A.beta2),
        imax(None if B.kappa is None else tadd(B.kappa, A.alpha),
             A.kappa))


def const2(pair):
    return Form2(None, None, None, pair)


# ---- сертификаты ----------------------------------------------------

def _laminar_req(req):
    """True, если required-интервалы попарно не пересекаются либо
    вложены (лемма 6; пересечение без вложения отклоняется рано)."""
    ivals = list(req.values())
    for i in range(len(ivals)):
        for j in range(i + 1, len(ivals)):
            a, b = ivals[i], ivals[j]
            lo, hi = max(a[0], b[0]), min(a[1], b[1])
            if lo <= hi and not (a[0] >= b[0] and a[1] <= b[1]
                                 or b[0] >= a[0] and b[1] <= a[1]):
                return False
    return True


def certs_I(n):
    """Случай I: одна строка x, 0<y1<y2<z<=x<=n-2."""
    for x in range(3, n - 1):
        for z in range(3, x + 1):
            for y1 in range(1, z - 1):
                for y2 in range(y1 + 1, z):
                    forbids = {(0, x)} | {(w, x) for w in range(1, z)}
                    req = {}
                    bit = 1
                    if z < x:
                        req[bit] = (z, x)
                        bit <<= 1
                    if y1 < y2 - 1:
                        req[bit] = (y1, y2 - 1)
                        bit <<= 1
                    if y2 < z - 1:
                        req[bit] = (y2, z - 1)
                    if not _laminar_req(req):
                        continue
                    yield {"kind": "I", "x": x, "y1": y1, "y2": y2,
                           "z": z, "forbids": forbids, "req": req,
                           "xs": (x,), "qs": (y1 - 1,)}


def certs_II(n):
    """Случай II: x1<x2<=n-2, 0<yi<zi<=xi; cross = (z2-1,y2)==(x1,y1)."""
    for x1 in range(1, n - 1):
        for x2 in range(x1 + 1, n - 1):
            for z1 in range(2, x1 + 1):
                for y1 in range(1, z1):
                    for z2 in range(2, x2 + 1):
                        for y2 in range(1, z2):
                            cross = (z2 - 1 == x1 and y2 == y1)
                            forbids = ({(0, x1)}
                                       | {(w, x1) for w in range(1, z1)}
                                       | {(0, x2)}
                                       | {(w, x2) for w in range(1, z2)})
                            req = {}
                            bit = 1
                            if z1 < x1:
                                req[bit] = (z1, x1)
                                bit <<= 1
                            if y1 < z1 - 1:
                                req[bit] = (y1, z1 - 1)
                                bit <<= 1
                            if z2 < x2:
                                req[bit] = (z2, x2)
                                bit <<= 1
                            if not cross and y2 < z2 - 1:
                                req[bit] = (y2, z2 - 1)
                            if not _laminar_req(req):
                                continue
                            q2 = None if y2 - 1 == x1 else y2 - 1
                            yield {"kind": "II", "x1": x1, "y1": y1,
                                   "z1": z1, "x2": x2, "y2": y2, "z2": z2,
                                   "cross": cross, "forbids": forbids,
                                   "req": req, "xs": (x1, x2),
                                   "qs": (y1 - 1, q2)}


# ---- двухпеременный DP ----------------------------------------------

def _B2_leaf(r, b, chi_bits, xs, qs, req):
    D = (b[r], (chi_bits >> r) & 1)
    if r == xs[0]:
        Fhat = Form2(None, 0, None, None)          # X1
        Ehat = Form2(None, 0, None, None)
    elif len(xs) > 1 and r == xs[1]:
        Fhat = Form2(None, None, 0, None)          # X2
        Ehat = Form2(None, None, 0, None)
    else:
        Fhat = Form2(1, None, None, tadd(D, 1))    # max(P+1, D+1)
        Ehat = const2(D)
    V = []
    for q in qs:
        V.append((Fhat, const2(D)) if r == q
                 else (None, None))
    mask = 0
    for bit, (rlo, rhi) in req.items():
        if (r, r) == (rlo, rhi):
            mask |= bit
    return (D, 0, Fhat, None, Ehat, tuple(V), mask)


def _B2_combine(L, R, hi, xs, qs, req, lo):
    (Dl, elll, Fl, Gl, El, Vl, ml) = L
    (Dr, ellr, Fr, Gr, Er, Vr, mr) = R
    D = tadd(tmax(Dl, Dr), 1)
    ell = 1 + elll
    if hi == xs[0]:
        Fhat = Form2(None, 0, None, None)
    elif len(xs) > 1 and hi == xs[1]:
        Fhat = Form2(None, None, 0, None)
    else:
        Fhat = Form2(1, None, None, tadd(D, 1))
    Ghat = form2_max(Gl, Fl, form2_compose(Gr, Fl) if Gr is not None
                     and Fl is not None else None)
    Ehat = form2_max(
        El,
        form2_compose(Gr, const2(Dl)) if Gr is not None else None,
        const2(D))
    V = []
    for i, q in enumerate(qs):
        if q is None:
            V.append((None, None))
        elif Vl[i][0] is not None:
            V.append(Vl[i])
        elif Vr[i][0] is not None:
            v, w = Vr[i]
            if q == hi:
                V.append((Fhat, const2(D)))
            else:
                V.append((form2_compose(v, Fl) if v is not None
                          else None,
                          form2_compose(v, const2(Dl)) if v is not None
                          else None))
        else:
            V.append((None, None))
    mask = ml | mr
    for bit, (rlo, rhi) in req.items():
        if (lo, hi) == (rlo, rhi):
            mask |= bit
    return (D, ell, Fhat, Ghat, Ehat, tuple(V), mask)


def dp_B2(b, chi_bits, dH, Csize, n, cert, target):
    """Двухпеременный DP для сертификата cert.
    Возвращает (states, accept).  target -- итоговая tagged-пара."""
    forbids = cert["forbids"]
    req = cert["req"]
    need = 0
    for bit in req:
        need |= bit
    xs = cert["xs"]
    qs = cert["qs"]
    states = {}
    for v in range(n):
        key = _B2_leaf(v, b, chi_bits, xs, qs, req)
        states[(v, v)] = {key: None}
    for length in range(2, n + 1):
        for lo in range(0, n - length + 1):
            hi = lo + length - 1
            acc = {}
            for k in range(lo + 1, hi + 1):
                if (lo, k - 1) in forbids or (k, hi) in forbids:
                    continue
                for lk in states[(lo, k - 1)]:
                    for rk in states[(k, hi)]:
                        key = _B2_combine(lk, rk, hi, xs, qs, req, lo)
                        if key not in acc:
                            acc[key] = (k, lk, rk)
            states[(lo, hi)] = acc
    root = states[(0, n - 1)]
    want_ell = 2 * n - 2 - Csize
    accept = []
    for key in root:
        D, ell, Fh, Gh, Eh, V, mask = key
        if D[0] != dH or ell != want_ell or (mask & need) != need:
            continue
        if Eh.alpha is not None:
            continue
        accept.append(key)
    return states, accept


def _walk_D(states, bp, lo, hi, tlo, thi):
    """D поддерева с интервалом [tlo,thi] по backpointer-цепочке."""
    if (lo, hi) == (tlo, thi):
        for key in states[(lo, hi)]:
            if states[(lo, hi)][key] == bp or bp is None:
                return key[0]
        raise AssertionError("subtree state not found")
    k, lk, rk = bp
    if tlo >= k:
        return _walk_D(states, states[(k, hi)][rk], k, hi, tlo, thi)
    return _walk_D(states, states[(lo, k - 1)][lk], lo, k - 1, tlo, thi)


def _root_V(states, key, lo, hi, qs, q):
    """Корневая V-аннотация маркера q: W-часть (константа)."""
    i = qs.index(q)
    return key[5][i][1]


def build_witness_B2(b, chi_bits, dH, Csize, n, cert, target):
    """Прогон DP для сертификата; при acceptance восстанавливает дерево,
    строит CellMap с двумя ячейками, проверяет прямым replay."""
    states, accept = dp_B2(b, chi_bits, dH, Csize, n, cert, target)
    if not accept:
        return None
    for key in accept:
        # значения сертификата
        req = cert["req"]
        vals = {}
        for bit, (tlo, thi) in req.items():
            vals[(tlo, thi)] = _walk_D(states, states[(0, n - 1)][key],
                                       0, n - 1, tlo, thi)
        qs = cert["qs"]
        Ws = {}
        for q in qs:
            if q is not None:
                w = _root_V(states, key, 0, n - 1, qs, q)
                if w is None or w.alpha is not None \
                        or w.beta2 is not None:
                    # P-зависимость невозможна (q < x2 < N-1);
                    # X2-зависимость невозможна (строка q раньше x2);
                    # X1-зависимость допустима (косвенный cross-output)
                    return None
                Ws[q] = w
        if cert["kind"] == "I":
            x, y1, y2, z = cert["x"], cert["y1"], cert["y2"], cert["z"]
            A = vals.get((z, x), (b[x], (chi_bits >> x) & 1))
            Bv = vals.get((y2, z - 1), (b[y2], (chi_bits >> y2) & 1))
            Cv = vals.get((y1, y2 - 1), (b[y1], (chi_bits >> y1) & 1))
            Q = Ws[y1 - 1].eval(None, (0, 0), None)
            W2 = tadd(tmax(A, Bv), 1)
            W1 = tadd(tmax(W2, Cv), 1)
            Op = tadd(tmax(W1, Q), 1)
            X1v = Op
            X2v = (0, 0)        # не используется
        else:
            x1, y1, z1 = cert["x1"], cert["y1"], cert["z1"]
            x2, y2, z2 = cert["x2"], cert["y2"], cert["z2"]
            A1 = vals.get((z1, x1), (b[x1], (chi_bits >> x1) & 1))
            B1 = vals.get((y1, z1 - 1), (b[y1], (chi_bits >> y1) & 1))
            Q1f = Ws[y1 - 1]
            Q1 = Q1f.eval(None, (0, 0), (0, 0))                 if (Q1f.beta1 is None and Q1f.beta2 is None) else None
            W1 = tadd(tmax(A1, B1), 1)
            O1 = tadd(tmax(W1, Q1), 1)
            A2 = vals.get((z2, x2), (b[x2], (chi_bits >> x2) & 1))
            if cert["cross"]:
                B2 = W1
            else:
                B2 = vals.get((y2, z2 - 1), (b[y2], (chi_bits >> y2) & 1))
            # косвенный cross-output: Q2 -- форма Ŵ[q2], подстановка O1;
            # при q2==x1 форма равна X1 (прямой случай), при q2<x1 --
            # константа; вырождение в базовый маркер запрещено.
            Q2 = Ws[y2 - 1].eval(None, O1, None)
            W2 = tadd(tmax(A2, B2), 1)
            O2 = tadd(tmax(W2, Q2), 1)
            X1v, X2v = O1, O2
        D, ell, Fh, Gh, Eh, V, mask = key
        val = Eh.eval(None, X1v, X2v)
        if val != target:
            continue
        # восстановление и прямой replay
        tree = _recover_B2(states, key, 0, n - 1)
        cells = set()
        tree_cells(tree, 0, n - 1, cells)
        rows = canonical_rows(cells, n)
        if cert["kind"] == "I":
            rows[cert["x"]] |= (1 << cert["y1"]) | (1 << cert["y2"])
            cells_added = [(cert["y1"], cert["x"]), (cert["y2"], cert["x"])]
        else:
            rows[cert["x1"]] |= 1 << cert["y1"]
            rows[cert["x2"]] |= 1 << cert["y2"]
            cells_added = [(cert["y1"], cert["x1"]),
                           (cert["y2"], cert["x2"])]
        cost, outs, _ = evaluate_rows(list(rows), b)
        tg, _ = tagged_replay(rows, b, {v for v in range(n)
                                        if (chi_bits >> v) & 1})
        if cost != Csize + 2 or max(tg) != target:
            return None
        return {"kind": cert["kind"], "rows": rows, "tree": tree,
                "cells": cells_added}
    return None


def _recover_B2(states, key, lo, hi):
    bp = states[(lo, hi)][key]
    if bp is None:
        return None
    k, lk, rk = bp
    return (k, _recover_B2(states, lk, lo, k - 1),
            _recover_B2(states, rk, k, hi))


def build_witness_k2(b, chi_bits, dH, Csize, n, target):
    """Перебор всех сертификатов k=2 (случаи I и II)."""
    for cert in certs_I(n):
        w = build_witness_B2(b, chi_bits, dH, Csize, n, cert, target)
        if w is not None:
            return w
    for cert in certs_II(n):
        w = build_witness_B2(b, chi_bits, dH, Csize, n, cert, target)
        if w is not None:
            return w
    return None
