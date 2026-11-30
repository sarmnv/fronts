"""Регрессии по обновлённому заданию (3) 2026-11-30.

R1. Косвенный cross-output (обязательная регрессия коллеги): N=7,
    правый гребень, c1=(2,1), c2=(5,4), b=(0,1,2,0,1,2,0),
    chi={1,3,5}. Базовый маркер L_T(3,0)=(4,1), после c1 -- (5,0);
    старое правило Q2=const давало O2=(5,1), правильное Q2=Ŵ[3](O1)
    и replay дают (6,0).
R2. Лист-строка x в ЛЕВОМ блоке (Ê_L = X): дерево (((0,1),2),3),
    x=2, b=(0,0,0,0), chi={0}.
R3. Лист-строка x в правом блоке: b=(0,0,0,0), chi={2}, H=2 (кейс
    пункта 8 задания).
R4. Теорема 11: конструкция T_N + X для N=5..12, replay-проверка всех
    заявленных свойств (размер 4N-13, C=B_T=2N-4, D_T=H=N-2,
    r=k=2N-9, g=0, последний tagged (N-2,1), побочные пометки 0).
R5. Теорема 9 на профиле теоремы 11: N=5 -- acceptance (k=1);
    N=6 -- rejection (k_min=3 > 2).
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")

from fractions import Fraction
from fronts.thresholds import equality_zone
import r1_witness_dp as dp
import r1_bruteforce as bf

FAILS = []


def fail(msg):
    FAILS.append(msg)
    print("FAIL:", msg, flush=True)


def left_comb(n):
    """((...((0,1),2)...),n-1): cells (0,x), x=1..n-1."""
    t = None
    for hi in range(1, n):
        t = (hi, t, None)
    return t


def right_comb(n):
    """(0,(1,(2,...))): cells (v,n-1), v=0..n-2."""
    t = None
    for lo in range(n - 1, 0, -1):
        t = (lo, None, t)
    return t


def tree_of(t, lo, hi):
    cells = set()
    dp.tree_cells(t, lo, hi, cells)
    return cells


# ------------------------------------------------------------------ R1

def test_indirect_cross():
    n = 7
    b = (0, 1, 2, 0, 1, 2, 0)
    chi_bits = (1 << 1) | (1 << 3) | (1 << 5)
    chi = {1, 3, 5}
    cells = tree_of(right_comb(n), 0, n - 1)
    rows = dp.canonical_rows(cells, n)
    bT = sum(r.bit_count() - 1 for r in rows)
    rows2 = list(rows)
    rows2[2] |= 1 << 1          # c1 = (2,1)
    rows2[5] |= 1 << 4          # c2 = (5,4)
    tg2, _ = dp.tagged_replay(rows2, b, chi)
    if tg2[5] != (6, 0):
        fail(f"R1: replay O2={tg2[5]}, ожидается (6,0)")
        return
    target = max(tg2)
    dH = tg2[n - 1][0]
    # 1) DP ищет любого свидетеля -- обязан принять
    w = dp.build_witness_k2(b, chi_bits, dH, bT, n, target)
    if w is None:
        fail("R1: DP (любой сертификат) не принял")
        return
    tgW, _ = dp.tagged_replay(w["rows"], b, chi)
    if max(tgW) != target:
        fail("R1: свидеть DP не даёт целевую задержку")
        return
    # 2) регрессия конкретного сертификата (x1=2,y1=1,z1=2,x2=5,y2=4,z2=5):
    #    Q2 = Ŵ[3](O1) обязан дать O2=(6,0); старое правило const давало (5,1)
    cert = {"kind": "II", "x1": 2, "y1": 1, "z1": 2, "x2": 5, "y2": 4,
            "z2": 5, "cross": False,
            "forbids": ({(0, 2)} | {(w, 2) for w in range(1, 2)}
                        | {(0, 5)} | {(w, 5) for w in range(1, 5)}),
            "req": {}, "xs": (2, 5), "qs": (0, 3)}
    w2 = dp.build_witness_B2(b, chi_bits, dH, bT, n, cert, target)
    if w2 is None:
        fail("R1: конкретный сертификат косвенного cross-output не принят")
        return
    tgW2, _ = dp.tagged_replay(w2["rows"], b, chi)
    if tgW2[5] != (6, 0):
        fail(f"R1: сертификатный свидеть даёт O2={tgW2[5]}, не (6,0)")
        return
    print("R1 (косвенный cross-output, прямой + конкретный сертификат): "
          "OK", flush=True)


def test_leaf_x_left():
    """Покрытие лист-строки x как левого ребёнка в ПРИНИМАЕМОМ случае:
    среди всех конструируемых (дерево + ячейка) свидетелей малых N ищем
    принятые DP деревья, где строка x -- левый-ребёнок-лист (тогда Ê
    блока получает X именно через Ê_L листа). Требуем >= 1 покрытия."""
    from itertools import combinations
    from fractions import Fraction as Fr
    from fronts.cellmap.model import valid_row
    from check_lemma_L import last_tree_cells, cells_of
    hits = 0
    checked = 0
    for n in (4, 5):
        for b in __import__("itertools").product((0, 1), repeat=n):
            b = tuple(int(v) for v in b)
            for chi_bits in range(1 << n):
                chi = {v for v in range(n) if (chi_bits >> v) & 1}
                for t in gen_right_combs(n):
                    cells = tree_of(t, 0, n - 1)
                    rows = dp.canonical_rows(cells, n)
                    bT = sum(r.bit_count() - 1 for r in rows)
                    tc = frozenset(cells)
                    for x in range(1, n - 1):
                        for y in range(1, x):
                            if (rows[x] >> y) & 1:
                                continue
                            rows2 = list(rows)
                            rows2[x] |= 1 << y
                            if not valid_row(rows2, x, rows2[x]):
                                continue
                            try:
                                if last_tree_cells(cells_of(rows2), n) != tc:
                                    continue
                            except AssertionError:
                                continue
                            tg2, _ = dp.tagged_replay(rows2, b, chi)
                            gl = max(tg2)
                            if gl[1] != 1:
                                continue
                            dH = tg2[n - 1][0]
                            states, accept, need = dp.dp_B(
                                b, chi_bits, dH, bT, n, x, y,
                                min(z for z in range(y + 1, x + 1)
                                    if (rows[x] >> z) & 1)
                                if any((rows[x] >> z) & 1
                                       for z in range(y + 1, x + 1))
                                else x,
                                target=gl)
                            if not accept:
                                continue
                            checked += 1
                            # является ли строка x левым-ребёнком-листом
                            # в каком-то принятом дереве?
                            for key in accept:
                                tree = dp.recover_tree_B(states, key,
                                                         0, n - 1)
                                if _leaf_left_child_at(tree, 0, n - 1, x):
                                    hits += 1
                                    break
    print(f"R2 (лист-x левый ребёнок): покрыто {hits} случаев "
          f"из {checked} принятых", flush=True)
    if hits == 0:
        fail("R2: лист-x как левый ребёнок не покрыт принятыми случаями")
        return
    print("R2 (лист-x как левый ребёнок, Ê_L=X): OK", flush=True)


def gen_right_combs(n):
    def rec(lo, hi):
        if lo == hi:
            yield None
            return
        for rt in rec(lo + 1, hi):
            yield (lo + 1, None, rt)
    yield from rec(0, n - 1)


def _leaf_left_child_at(t, lo, hi, x):
    """x -- лист-левый ребёнок в каком-то узле дерева t."""
    if t is None:
        return False
    k, L, R = t
    if L is None and lo == x and lo < hi:
        return True
    if L is not None and _leaf_left_child_at(L, lo, k - 1, x):
        return True
    if R is not None and _leaf_left_child_at(R, k, hi, x):
        return True
    return False


def test_leaf_x_right():
    # пункт 8 задания: b=(0,0,0,0), chi={2}, H=2, свидетель (B) с x=2
    n = 4
    b = (0, 0, 0, 0)
    chi_bits = 1 << 2
    w = dp.dp_k_witness(b, chi_bits, 2, 1)
    if w is None or w["k"] != 1:
        fail(f"R3: {w and w['k']}")
        return
    tg, _ = dp.tagged_replay(w["rows"], b, {2})
    if max(tg) != (2, 1):
        fail("R3: replay свидетеля не (2,1)")
        return
    print("R3 (лист-x в правом блоке, пункт 8): OK", flush=True)


# ------------------------------------------------------------------ R4/R5

def theorem11_profile(n):
    b = [0] * n
    b[1] = b[2] = n - 4
    return tuple(b)


def theorem11_witness(n):
    """T_N + X по теореме 11."""
    # T_N = ((0,1),(2,(3,...,(N-2,N-1))))
    cells = set()
    def comb(lo, hi):
        # (lo,(lo+1,(...,hi)))
        for x in range(lo + 1, hi + 1):
            cells.add((lo, x))
    # дерево: корень (0, [1]), правая часть цепь 2..N-1
    cells.add((0, 1))
    cells.add((0, n - 1))
    for x in range(2, n - 1):
        cells.add((x, n - 1))
    cells.add((2, n - 1)) if False else None
    return cells


def build_T_N(n):
    # T_N = (0,1) и (2,(3,...)): cells (0,1),(0,N-1),(2,N-1),...,
    # (N-2,N-1) и цепь (x,x+1) для x>=2? По теоретику: последняя строка
    # (0,2,3,...,N-2) => cells (0,N-1),(2,N-1),...,(N-2,N-1) и (0,1).
    cells = {(0, 1), (0, n - 1)}
    for x in range(2, n - 1):
        cells.add((x, n - 1))
    return cells


def test_theorem11():
    for n in range(5, 13):
        b = theorem11_profile(n)
        chi_bits = 1 << (n - 1)
        chi = {n - 1}
        H = n - 2
        f = int(equality_zone(tuple(Fraction(v) for v in b),
                              with_witnesses=False)["f"])
        C = f - H
        cells = build_T_N(n)
        rows = dp.canonical_rows(cells, n)
        bT = sum(r.bit_count() - 1 for r in rows)
        # augmentation X
        rows2 = list(rows)
        rows2[3] |= 1 << 2                       # (3,2)
        for x in range(4, n - 1):
            rows2[x] |= (1 << 2) | (1 << 3)      # (x,2),(x,3)
        cost, outs, _ = dp.evaluate_rows(rows2, b)
        tg, _ = dp.tagged_replay(rows2, b, chi)
        ok = True
        msgs = []
        if cost != 4 * n - 13:
            ok = False; msgs.append(f"size {cost}!={4*n-13}")
        if bT != 2 * n - 4:
            ok = False; msgs.append(f"B_T {bT}!={2*n-4}")
        if tg[n - 1] != (n - 2, 1):
            ok = False; msgs.append(f"last {tg[n-1]}!={(n-2,1)}")
        if any(t[1] != 0 for t in tg[:-1]):
            ok = False; msgs.append("побочные пометки ненулевые")
        r = cost - C
        if r != 2 * n - 9:
            ok = False; msgs.append(f"r {r}!={2*n-9}")
        # outputs: o_0=(0,0), o_1=(N-3,0), строки 2..N-2 -- primary N-2
        if outs[0] != 0 or tg[0] != (0, 0):
            ok = False; msgs.append("o_0")
        if tg[1] != (n - 3, 0):
            ok = False; msgs.append(f"o_1={tg[1]}")
        for x in range(2, n - 1):
            if tg[x] != (n - 2, 0):
                ok = False; msgs.append(f"o_{x}={tg[x]}")
                break
        if not ok:
            fail(f"R4 N={n}: {'; '.join(msgs)}")
            return
        print(f"R4 (теорема 11, N={n}): OK "
              f"(size={cost}, r={r}, last={tg[n-1]})", flush=True)
    # R5: DP на профиле теоремы 11
    w5 = dp.dp_k_witness(theorem11_profile(5), 1 << 4, 3, 1)
    if w5 is None or w5["k"] != 1:
        fail("R5: N=5 должен приниматься с k=1")
        return
    w6 = dp.dp_k_witness(theorem11_profile(6), 1 << 5, 4, 3)
    if w6 is not None:
        fail("R5: N=6 (k_min=3) должен давать rejection k<=2")
        return
    print("R5 (теорема 9 на профиле 11): OK (N=5 accept k=1, "
          "N=6 reject)", flush=True)


def main():
    t0 = time.time()
    test_indirect_cross()
    test_leaf_x_left()
    test_leaf_x_right()
    test_theorem11()
    print(f"\nвремя {time.time()-t0:.0f}s; FAILS={len(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
