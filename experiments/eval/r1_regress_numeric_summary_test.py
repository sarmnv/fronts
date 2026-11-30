"""Обязательный regression §3.9 задания (6): numeric summary недостаточен
для memoization (контрпример раздела 6.20).

Параметры: N=6, b=(2,3,0,0,0,1), chi={1,3,5}, H=5, C=8.
Нули в записях деревьев -- листья 0..5 слева направо; пара (a,b) --
узел (L=a, R=b) в нотации коллеги, конвертируем в (k,L,R).

Проверки:
1. T1=(0,(0,(0,((0,0),0)))), T2=(0,(0,((0,0),(0,0)))).
2. Оба: B_T=9, sigma=((5,1),3,1,4,(6,1),(6,1)).
3. T1: валидные сохраняющие one-cell вставки ровно (2,1),(3,2),(4,2),
   каждая даёт (6,1); ни одна не принимается как (5,1).
4. T2: вставки (2,1),(3,1),(4,3) дают (6,1); (4,2) принимается с (5,1).
5. T2+(4,2): replay -- rows ((),(0),(0),(0,2),(0,2),(0,1,2,4)) (без
   диагоналей), размер 10=C+2, последнее дерево T2, outputs
   ((2,0),(4,1),(5,1),(5,1),(5,1),(5,1)).
6. sigma-равенство T1/T2 при разном acceptance -- зафиксировано.
"""
from __future__ import annotations

import sys

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")

from fronts.cellmap.model import evaluate_rows, valid_row
from check_lemma_L import last_tree_cells, cells_of
import r1_witness_dp as dp

FAILS = []


def fail(msg):
    FAILS.append(msg)
    print("FAIL:", msg, flush=True)


def pair_tree(t, lo, hi):
    """Нотация коллеги: 0 = лист; (a,b) = узел (L=a, R=b)."""
    if t == 0:
        return None
    a, b = t
    lk = _leaves(a)
    L = pair_tree(a, lo, lo + lk - 1)
    R = pair_tree(b, lo + lk, hi)
    return (lo + lk, L, R)


def _leaves(t):
    if t == 0:
        return 1
    a, b = t
    return _leaves(a) + _leaves(b)


def tree_cells(t, lo, hi, acc):
    if t is None:
        return
    k, L, R = t
    acc.add((lo, hi))
    tree_cells(L, lo, k - 1, acc)
    tree_cells(R, k, hi, acc)


def sigma_tree(t, lo, hi, b, chi_bits):
    """sigma=(D,m,ell,gamma,theta,E) напрямую по дереву."""
    if t is None:
        v = lo
        D = (b[v], (chi_bits >> v) & 1)
        return (D, b[v], 0, None, None, D)
    k, L, R = t
    sl = sigma_tree(L, lo, k - 1, b, chi_bits)
    sr = sigma_tree(R, k, hi, b, chi_bits)
    return dp.sigma_combine(sl, sr)


def valid_insertions(rows, tc, n):
    """Все валидные сохраняющие last-tree одноячеечные добавления."""
    out = []
    for x in range(1, n):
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
            out.append((x, y))
    return out


def main():
    n = 6
    b = (2, 3, 0, 0, 0, 1)
    chi_bits = (1 << 1) | (1 << 3) | (1 << 5)
    chi = {1, 3, 5}
    H, C = 5, 8
    # f(b) проверка
    from fractions import Fraction
    from fronts.thresholds import equality_zone
    f = int(equality_zone(tuple(Fraction(v) for v in b),
                          with_witnesses=False)["f"])
    if f != 13 or f - H != C:
        fail(f"f={f}, C={f-H}, ожидается 13/8")

    T1 = pair_tree((0, (0, (0, ((0, 0), 0)))), 0, n - 1)
    T2 = pair_tree((0, (0, ((0, 0), (0, 0)))), 0, n - 1)
    sig_want = ((5, 1), 3, 1, 4, (6, 1), (6, 1))
    datas = {}
    for name, t in (("T1", T1), ("T2", T2)):
        cells = set()
        tree_cells(t, 0, n - 1, cells)
        rows = dp.canonical_rows(cells, n)
        cost = sum(r.bit_count() - 1 for r in rows)
        sig = sigma_tree(t, 0, n - 1, b, chi_bits)
        datas[name] = (t, cells, rows, cost, sig)
        if cost != 9:
            fail(f"{name}: B_T={cost}, ожидается 9")
        if sig != sig_want:
            fail(f"{name}: sigma={sig}, ожидается {sig_want}")
    if FAILS:
        return 1
    print("п.1-2: T1/T2 построены, B_T=9, sigma совпал: OK", flush=True)

    # п.3/4: таблицы вставок
    want = {"T1": {(2, 1): (6, 1), (3, 2): (6, 1), (4, 2): (6, 1)},
            "T2": {(2, 1): (6, 1), (3, 1): (6, 1), (4, 3): (6, 1),
                   (4, 2): (5, 1)}}
    for name in ("T1", "T2"):
        _, _, rows, _, _ = datas[name]
        tc = last_tree_cells(cells_of(rows), n)
        ins = valid_insertions(rows, tc, n)
        got = {}
        for (x, y) in ins:
            rows2 = list(rows)
            rows2[x] |= 1 << y
            tg, _ = dp.tagged_replay(rows2, b, chi)
            got[(x, y)] = max(tg)
        if got != want[name]:
            fail(f"{name}: вставки {got}, ожидается {want[name]}")
            return 1
        print(f"п.3/4 ({name}): вставки и задержки совпали: OK",
              flush=True)

    # п.5: свидетель T2+(4,2)
    _, _, rows, _, _ = datas["T2"]
    rowsW = list(rows)
    rowsW[4] |= 1 << 2
    costW, outsW, _ = evaluate_rows(rowsW, b)
    tgW, _ = dp.tagged_replay(rowsW, b, chi)
    tc2 = last_tree_cells(cells_of(rowsW), n)
    cells2 = set()
    tree_cells(T2, 0, n - 1, cells2)
    nondiag = [sorted(u for u in range(x + 1)
                      if (rowsW[x] >> u) & 1 and u != x)
               for x in range(n)]
    want_rows = [[], [0], [0], [0, 2], [0, 2], [0, 1, 2, 4]]
    if nondiag != want_rows:
        fail(f"rows свидетеля {nondiag}, ожидается {want_rows}")
    if costW != 10:
        fail(f"размер {costW}, ожидается 10=C+2")
    if tc2 != frozenset(cells2):
        fail("последнее дерево свидетеля != T2")
    if tgW != [(2, 0), (4, 1), (5, 1), (5, 1), (5, 1), (5, 1)]:
        fail(f"outputs свидетеля {tgW}")
    if FAILS:
        return 1
    print("п.5: replay свидетеля T2+(4,2) подтверждён: OK", flush=True)
    print("\nИТОГ: regression §3.9 полностью OK; sigma-равенство при "
          "разном future acceptance зафиксировано (memoization обязана "
          "хранить structural context).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
