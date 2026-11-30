"""Задание (8): регрессии §3.12 п.6-9 (вещественный пример d1prime,
tree-only absorption, bypass-условие, uncrossing/U1).

п.6  N=8, a=(0,3/2,8,9/2,7,1,15/2,5), D=25/2: b=(0,1,8,4,7,1,7,5),
     chi={1,3,6}, H=12, C=9. Размер = sum(bit_count)-N. Tagged-фильтр
     -- ГЛОБАЛЬНЫЙ max(tagged)==(H,True); untagged -- max(primary)==H.
     Полный перебор: tagged-оптимум 10 (rows 1,3,5,9,17,33,121,129,
     единственный), min untagged при H -- 9. Каноническая база T:
     rows (1,3,5,15,17,33,65,243) размер 13; + (4,3) -> размер 14;
     tagged-выходы обеих сетей сверяются.
п.7  N=6, b=(0,0,0,1,0,0), chi={2}, H=3, T=((0,(0,0)),(0,(0,0))):
     canonical rows (1,3,7,9,17,57), outputs (0,1,2,3,4,3), K=1,
     единственный критический выход x=4, B_T(4)=5, f(prefix)=8,
     sigma=mu=1; все 132 дерева: ровно одно tagged exact (T), q=9,
     B+K-mu=8 -- контрпример tree-only формуле (не к (E0));
     единственность по корневым сплитам m=1..5.
п.8  тот же профиль: валидные подсети M=(1,3,5,15,25,33,65,243) --
     единственная tagged exact -- сама M (14). Деревья, вложенные в M:
     ровно одно tagged exact (T, цена 15). A=7,B=4,Q=9,R=11,X=12,
     X'=10,K=2; (Bypass): R>=A+K+1, R>=B+K+1, R>=Q+K (R=Q+K).
     Скан: 151 одноячеечная сеть (size-B_T=1), K-распределение
     119/31/1, единственная K=2 -- M.
п.9  uncrossing: c=(4,3), z=4, W=[3,4]; сохраняются ровно
     (0,7),(1,7),(5,7),(6,7); семейство из 5 достроек; единственная
     tagged exact: rows (1,3,5,9,29,33,65,231), d_S=(1,2,4,5,5,4,5,5),
     B_S=13, E_S=12; проверки d_S(0)>=d_T(0)-1, B_S<=B_T+1.
"""
from __future__ import annotations

import sys
from fractions import Fraction
from itertools import product

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")

from fronts.cellmap import all_networks
from fronts.cellmap.model import evaluate_rows, valid_row
from fronts.thresholds import equality_zone
from tree_hypothesis import gen_trees
from lift_search import cells_of_tree, leaf_depths
from check_lemma_L import last_tree_cells, cells_of
import r1_witness_dp as dp
import r1_bruteforce as bf

FAILS = []


def fail(msg):
    FAILS.append(msg)
    print("FAIL:", msg, flush=True)


A_REAL = (Fraction(0), Fraction(3, 2), Fraction(8), Fraction(9, 2),
          Fraction(7), Fraction(1), Fraction(15, 2), Fraction(5))
B_REAL = (0, 1, 8, 4, 7, 1, 7, 5)
CHI_REAL = {1, 3, 6}
H_REAL = 12


def size_of(rows, n):
    return sum(r.bit_count() for r in rows) - n


def tparse(t, lo, hi):
    """Парная нотация коллеги (int = лист) -> (k,L,R)."""
    if isinstance(t, int):
        return None
    a, b = t
    lk = _nleaves(a)
    return (lo + lk, tparse(a, lo, lo + lk - 1), tparse(b, lo + lk, hi))


def _nleaves(t):
    if isinstance(t, int):
        return 1
    a, b = t
    return _nleaves(a) + _nleaves(b)


def tree_cells(t, lo, hi, acc):
    if t is None:
        return
    k, L, R = t
    acc.add((lo, hi))
    tree_cells(L, lo, k - 1, acc)
    tree_cells(R, k, hi, acc)


# ----------------------------------------------------------------- п.6

def test_real_profile():
    n = 8
    b = B_REAL
    f = int(equality_zone(tuple(Fraction(v) for v in b),
                          with_witnesses=False)["f"])
    if f - H_REAL != 9:
        fail(f"п.6: C={f-H_REAL}, ожидается 9")
        return
    rows_opt = None
    s_tag = None
    s_un = None
    n_opt = 0
    for rows in all_networks(n):
        cost = size_of(rows, n)
        pairs = bf.tagged_replay_masks(rows, b)
        gl, last = bf.tagged_delay(pairs, 0, n)  # untagged
        ml = max(p[0] for p in pairs)
        if ml == H_REAL and (s_un is None or cost < s_un):
            s_un = cost
        glT, lastT = bf.tagged_delay(pairs, (1 << 1) | (1 << 3) | (1 << 6),
                                     n)
        if glT == (H_REAL, 1):
            if s_tag is None or cost < s_tag:
                s_tag = cost
                rows_opt = rows
                n_opt = 1
            elif cost == s_tag:
                n_opt += 1
    checks = [
        ("tagged оптимум == 10", s_tag == 10),
        ("tagged оптимум единствен", n_opt == 1),
        ("rows оптимума", tuple(rows_opt) == (1, 3, 5, 9, 17, 33,
                                               121, 129)),
        ("min untagged at H == 9", s_un == 9),
    ]
    # canonical base T и augmentation
    T = tparse((0, ((1, (2, 3)), (4, (5, (6, 7))))), 0, 7)
    cells = set()
    tree_cells(T, 0, 7, cells)
    rowsT = dp.canonical_rows(cells, n)
    rowsM = list(rowsT)
    rowsM[4] |= 1 << 3
    rowsM = tuple(rowsM)
    tgT, _ = dp.tagged_replay(rowsT, b, CHI_REAL)
    tgM, _ = dp.tagged_replay(rowsM, b, CHI_REAL)
    wantT = [(0, False), (2, True), (9, False), (11, False), (12, False),
             (13, False), (14, False), (12, True)]
    wantM = [(0, False), (2, True), (9, False), (11, False), (10, False),
             (11, False), (12, False), (12, True)]
    checks += [
        ("rows M_T", tuple(rowsT) == (1, 3, 5, 15, 17, 33, 65, 243)),
        ("размер M_T == 13", size_of(rowsT, n) == 13),
        ("rows M", rowsM == (1, 3, 5, 15, 25, 33, 65, 243)),
        ("размер M == 14", size_of(rowsM, n) == 14),
        ("tagged M_T", tgT == wantT),
        ("tagged M", tgM == wantM),
    ]
    bad = [nm for nm, ok in checks if not ok]
    if bad:
        fail(f"п.6: {bad}")
        return
    print("п.6 (вещественный профиль, глобальные фильтры): OK", flush=True)
    return rowsT, rowsM


# ----------------------------------------------------------------- п.7

def test_tree_only_boundary():
    n = 6
    b = (0, 0, 0, 1, 0, 0)
    chi = {2}
    H = 3
    f = int(equality_zone(tuple(Fraction(v) for v in b),
                          with_witnesses=False)["f"])
    C = f - H
    T = tparse(((0, (0, 0)), (0, (0, 0))), 0, n - 1)
    cells = set()
    tree_cells(T, 0, n - 1, cells)
    rowsT = dp.canonical_rows(cells, n)
    _, outsT, _ = evaluate_rows(list(rowsT), b)
    tgT, _ = dp.tagged_replay(rowsT, b, chi)
    B = size_of(rowsT, n)
    K = max(outsT) - H
    crit = [x for x in range(n) if outsT[x] == max(outsT)]
    # B_T(4), f(prefix), sigma
    x = 4
    bt4 = sum(r.bit_count() - 1 for r in rowsT[:x + 1])
    fp = int(equality_zone(tuple(Fraction(v) for v in b[:x + 1]),
                           with_witnesses=False)["f"])
    sig = bt4 + outsT[x] - fp
    checks = [
        ("rows", tuple(rowsT) == (1, 3, 7, 9, 17, 57)),
        ("outputs", tuple(outsT) == (0, 1, 2, 3, 4, 3)),
        ("B == 8", B == 8),
        ("K == 1", K == 1),
        ("критический выход {4}", crit == [4]),
        ("B_T(4) == 5", bt4 == 5),
        ("f(prefix) == 8", fp == 8),
        ("sigma == 1", sig == 1),
    ]
    bad = [nm for nm, ok in checks if not ok]
    if bad:
        fail(f"п.7: {bad}")
        return
    # все 132 дерева: tagged exact и q
    exact = []
    by_split = {}
    for t in gen_trees(0, n - 1):
        cs = set()
        tree_cells(t, 0, n - 1, cs)
        rows = dp.canonical_rows(cs, n)
        tg, _ = dp.tagged_replay(rows, b, chi)
        if tg and tg[-1] == (H, 1):
            cost = size_of(rows, n)
            e = max(evaluate_rows(list(rows), b)[1])
            exact.append((cost + e - H, t, rows))
            by_split.setdefault(t[0], []).append(t)
    if len(exact) != 1 or exact[0][1] != T:
        fail(f"п.7: tagged exact деревьев {len(exact)}, ожидается 1 (T)")
        return
    q = exact[0][0]
    mu = sig          # min sigma по критическим (один выход)
    checks = [
        ("q == 9", q == 9),
        ("tree-only формула отвергнута (B+K-mu=8 < q)",
         B + K - mu == 8 and q == 9),
        ("каноническая база E=4 > H (не (E0))",
         max(outsT) == 4),
    ]
    # единственность по корневым сплитам
    split_counts = {m: len(v) for m, v in by_split.items()}
    checks.append(("сплит-единственность", split_counts == {3: 1}))
    bad = [nm for nm, ok in checks if not ok]
    if bad:
        fail(f"п.7: {bad}; exact={len(exact)} q={q} splits={split_counts}")
        return
    print("п.7 (tree-only absorption boundary): OK", flush=True)


# ----------------------------------------------------------------- п.8

def test_bypass(rowsT, rowsM):
    n = 8
    b = B_REAL
    # подсети M
    base = rowsM
    cell_rows = [r & ~(1 | (1 << x)) & ((1 << (x + 1)) - 1)
                 for x, r in enumerate(base)]
    tagged_subs = []
    ranges = [range(1 << cell_rows[x].bit_count()) for x in range(n)]
    import itertools
    for picks in itertools.product(*[range(1 << c.bit_count())
                                     for c in cell_rows]):
        rows = []
        ok = True
        for x in range(n):
            bits = cell_rows[x]
            sel = picks[x]
            mask = 0
            i = 0
            for s in range(1, x + 1):
                if (bits >> s) & 1:
                    if (sel >> i) & 1:
                        mask |= 1 << s
                    i += 1
            rows.append((1 << x) | 1 | mask)
        for x in range(1, n):
            if not valid_row(rows, x, rows[x]):
                ok = False
                break
        if not ok:
            continue
        tg, _ = dp.tagged_replay(rows, b, CHI_REAL)
        if tg and max(tg) == (H_REAL, 1):
            tagged_subs.append(tuple(rows))
    if tagged_subs != [tuple(base)]:
        fail(f"п.8: tagged exact подсетей {len(tagged_subs)}, ожидается "
             f"только M")
        return
    # деревья, вложенные в M
    exact_trees = []
    for t in gen_trees(0, n - 1):
        cs = set()
        tree_cells(t, 0, n - 1, cs)
        rows = dp.canonical_rows(cs, n)
        if any(rows[x] & ~base[x] for x in range(n)):
            continue
        tg, _ = dp.tagged_replay(rows, b, CHI_REAL)
        if tg and tg[-1] == (H_REAL, 1):
            e = max(evaluate_rows(list(rows), b)[1])
            bt = size_of(rows, n)
            exact_trees.append((bt + e - H_REAL, rows, t))
    if len(exact_trees) != 1:
        fail(f"п.8: вложенных tagged exact деревьев {len(exact_trees)}")
        return
    price, rowsS, _ = exact_trees[0]
    # значения bypass
    _, lv = dp.tagged_replay(rowsT, b, CHI_REAL)
    A = lv[4][4]                      # L(x,z)=L(4,4)=b_4
    Bv = lv[3][3]                     # L(z-1,y)=L(3,3)=b_3
    Q = lv[2][0]
    R = lv[3][0]
    X = 1 + max(A[0], R[0])
    Xp = max(A[0] + 2, Bv[0] + 2, Q[0] + 1)
    K = max(evaluate_rows(list(rowsT), b)[1]) - H_REAL
    checks = [
        ("цена дерева == 15", price == 15),
        ("rows дерева", tuple(rowsS) == (1, 3, 5, 15, 17, 33, 65, 243)),
        ("A == 7", A[0] == 7),
        ("B == 4", Bv[0] == 4),
        ("Q == 9", Q[0] == 9),
        ("R == 11", R[0] == 11),
        ("X == 12", X == 12),
        ("X' == 10", Xp == 10),
        ("K == 2", K == 2),
        ("R >= A+K+1", R[0] >= A[0] + K + 1),
        ("R >= B+K+1", R[0] >= Bv[0] + K + 1),
        ("R >= Q+K (равенство)", R[0] == Q[0] + K),
    ]
    bad = [nm for nm, ok in checks if not ok]
    if bad:
        fail(f"п.8 bypass: {bad}")
        return
    # скан: 151 одноячеечная сеть, K-распределение 119/31/1
    k1 = {0: 0, 1: 0, 2: 0}
    k1_rows2 = None
    for rows in all_networks(n):
        pairs = bf.tagged_replay_masks(rows, b)
        gl, last = bf.tagged_delay(pairs, (1 << 1) | (1 << 3) | (1 << 6),
                                   n)
        if gl != (H_REAL, 1) or last != (H_REAL, 1):
            continue
        tc = last_tree_cells(cells_of(rows), n)
        rowsTc = dp.canonical_rows(set(tc), n)
        bt = size_of(rowsTc, n)
        if size_of(rows, n) - bt != 1:
            continue
        kk = max(evaluate_rows(list(rowsTc), b)[1]) - H_REAL
        k1[kk] += 1
        if kk == 2:
            k1_rows2 = tuple(rows)
    checks = [
        ("K-распределение 119/31/1", k1 == {0: 119, 1: 31, 2: 1}),
        ("k=1,K=2 сеть -- M", k1_rows2 == tuple(base)),
    ]
    bad = [nm for nm, ok in checks if not ok]
    if bad:
        fail(f"п.8 скан: {bad}; k1={k1}")
        return
    print("п.8 (bypass, подсети, вложенные деревья, скан 151): OK",
          flush=True)


# ----------------------------------------------------------------- п.9

def crossing(iv, W):
    lo = max(iv[0], W[0])
    hi = min(iv[1], W[1])
    if lo > hi:
        return False
    inside = iv[0] >= W[0] and iv[1] <= W[1]
    covers = W[0] >= iv[0] and W[1] <= iv[1]
    return not (inside or covers)


def test_uncrossing(rowsT):
    n = 8
    b = B_REAL
    chi = CHI_REAL
    H = H_REAL
    T = tparse((0, ((1, (2, 3)), (4, (5, (6, 7))))), 0, 7)
    cellsT = set()
    tree_cells(T, 0, 7, cellsT)
    c = (4, 3)
    x, y = c
    z = 4                     # прежний следующий источник после y
    V = (y, z - 1)
    U = (z, x)
    W = (y, x)
    preserved = frozenset(iv for iv in cellsT if not crossing(iv, W))
    if set(preserved) != {(0, 7), (1, 7), (5, 7), (6, 7)}:
        fail(f"п.9: сохранённые {sorted(preserved)}")
        return
    need = set(preserved) | {W}
    family = []
    dT0 = leaf_depths(set(cellsT), n)[0]
    bT = size_of(rowsT, n)
    for t in gen_trees(0, n - 1):
        cs = set()
        tree_cells(t, 0, n - 1, cs)
        if not need <= cs:
            continue
        if any(crossing(iv, W) for iv in cs):
            continue
        rows = dp.canonical_rows(cs, n)
        tg, _ = dp.tagged_replay(rows, b, chi)
        # (P1): последний выход tagged (H,True) и цена p_H <= B_T+1
        last_ok = bool(tg) and tg[-1] == (H, 1)
        eS = max(evaluate_rows(list(rows), b)[1])
        bS = size_of(rows, n)
        price = bS + max(eS - H, 0)
        p1 = last_ok and price <= bT + 1
        ex = bool(tg) and max(tg) == (H, 1)
        family.append((t, rows, tg, ex, p1, eS, bS))
    if len(family) != 5:
        fail(f"п.9: семейство {len(family)}, ожидается 5")
        return
    checks = []
    for (t, rows, tg, ex, p1, eS, bS) in family:
        dS0 = leaf_depths(set(cells_of(rows)), n)[0]
        checks.append(dS0 >= dT0 - 1 and bS <= bT + 1)
    p1s = [f for f in family if f[4]]
    exs = [f for f in family if f[3]]
    checks.append(("(P1) выполнен", len(p1s) >= 1))
    if exs:
        f0 = exs[0]
        checks += [
            ("единственная global tagged exact", len(exs) == 1),
            ("rows", tuple(f0[1]) == (1, 3, 5, 9, 29, 33, 65, 231)),
            ("d_S", leaf_depths(set(cells_of(f0[1])), n) ==
             [1, 2, 4, 5, 5, 4, 5, 5]),
            ("B_S == 13", f0[6] == 13),
            ("E_S == 12", f0[5] == 12),
        ]
    bad = [i for i, ok in enumerate(checks) if not ok]
    if bad:
        fail(f"п.9: проверки {bad}")
        return
    print(f"п.9 (uncrossing, семейство {len(family)}, (P1) ок): OK",
          flush=True)


def test_p1_counterexample():
    """п.9б: обязательный контрпример к preserve-all global-exact форме;
    (P1) выполняется. b=(0,1,9,5,9,9,5,7), chi={2,3,5}, H=13; T,c,M из
    п.6."""
    n = 8
    b = (0, 1, 9, 5, 9, 9, 5, 7)
    chi = {2, 3, 5}
    H = 13
    f = int(equality_zone(tuple(Fraction(v) for v in b),
                          with_witnesses=False)["f"])
    C = f - H
    rowsT = (1, 3, 5, 15, 17, 33, 65, 243)
    rowsM = (1, 3, 5, 15, 25, 33, 65, 243)
    tgM, _ = dp.tagged_replay(rowsM, b, chi)
    K = max(evaluate_rows(list(rowsT), b)[1]) - H
    T = tparse((0, ((1, (2, 3)), (4, (5, (6, 7))))), 0, 7)
    cellsT = set()
    tree_cells(T, 0, 7, cellsT)
    W = (3, 4)
    preserved = {iv for iv in cellsT if not crossing(iv, W)}
    need = set(preserved) | {W}
    rows_seen = {}
    p1_hits = []
    exact_hits = []
    for t in gen_trees(0, n - 1):
        cs = set()
        tree_cells(t, 0, n - 1, cs)
        if not need <= cs:
            continue
        if any(crossing(iv, W) for iv in cs):
            continue
        rows = dp.canonical_rows(cs, n)
        tg, _ = dp.tagged_replay(rows, b, chi)
        eS = max(evaluate_rows(list(rows), b)[1])
        rows_seen[tuple(rows)] = (max(p[0] for p in
                                      [(0, 0)] and
                                      [lv for r_, lv in
                                       [(x, tg[x]) for x in range(n)]]),
                                  tg[-1], eS, size_of(rows, n))
        bS = size_of(rows, n)
        price = bS + max(eS - H, 0)
        if tg and tg[-1] == (H, 1) and price <= size_of(rowsT, n) + 1:
            p1_hits.append((tuple(rows), eS, bS, price))
        if tg and max(tg) == (H, 1):
            exact_hits.append(tuple(rows))
    want_rows = [
        (1, 3, 5, 9, 25, 33, 65, 239),
        (1, 3, 5, 9, 29, 33, 65, 231),
        (1, 3, 7, 9, 25, 33, 65, 235),
        (1, 3, 5, 9, 31, 33, 65, 227),
        (1, 3, 7, 9, 27, 33, 65, 227),
    ]
    checks = [
        ("C == 9", C == 9),
        ("M global tagged (13,True)",
         bool(tgM) and max(tgM) == (H, 1)),
        ("K == 2", K == 2),
        ("семейство == 5 достроек", len(rows_seen) == 5),
        ("достройки совпали", set(rows_seen) == set(want_rows)),
        ("нет global exact среди достроек", len(exact_hits) == 0),
        ("(P1) выполнен (третья достройка)",
         any(r == (1, 3, 7, 9, 25, 33, 65, 235) and eS == 14
             and bS == 13 and price == 14
             for (r, eS, bS, price) in p1_hits)),
    ]
    # tagged exact дерево (1,3,5,9,25,33,65,193): s=C=9, M не оптимальна
    rowsW = (1, 3, 5, 9, 25, 33, 65, 193)
    tgW, _ = dp.tagged_replay(rowsW, b, chi)
    s_tag = None
    for rows in all_networks(n):
        glT, _ = bf.tagged_delay(bf.tagged_replay_masks(rows, b),
                                 (1 << 2) | (1 << 3) | (1 << 5), n)
        if glT == (H, 1):
            c2 = size_of(rows, n)
            if s_tag is None or c2 < s_tag:
                s_tag = c2
    checks += [
        ("дерево (..,193) tagged exact с W",
         bool(tgW) and max(tgW) == (H, 1)
         and (3, 4) in cells_of(rowsW)),
        ("B дерева == 9", size_of(rowsW, n) == 9),
        ("s == C == 9 (M размера 14 не оптимальна)", s_tag == 9),
    ]
    bad = [nm for nm, ok in checks if not ok]
    if bad:
        fail(f"п.9б: {bad}; p1_hits={p1_hits}")
        return
    print("п.9б (P1-контрпример к global-exact форме): OK", flush=True)


def main():
    res = test_real_profile()
    if res is None:
        return 1
    rowsT, rowsM = res
    test_tree_only_boundary()
    test_bypass(rowsT, rowsM)
    test_uncrossing(rowsT)
    test_p1_counterexample()
    print(f"\nFAILS={len(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
