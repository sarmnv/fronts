"""Лёгкий regression по лемме 9: split-генерация цепочек и
экспоненциальный structural interface (обновление коллеги).

Проверки:
1. Рекурсии t_p = 1 + t_{p-1}^2, c_p = 1 + c_{p-1}(1+t_{p-1}),
   база t_0 = c_0 = 1: c = 3, 10, 61, 1648 при p = 1..4;
   нижняя оценка c_p >= 2^{2^{p-2}}.
2. Split-генерация (лемма 9): множества разбиений
     T(U) = {[U]} ∪ {a ∪ b : a ∈ T(A), b ∈ T(B)}
     C(U) = {[U]} ∪ C(B) ∪ {c ∪ t : c ∈ C(A), t ∈ T(B)}
   для U = U_p дают |T| = t_p, |C| = c_p без перебора подмножеств.
3. Явное дерево (0,(U_p,(0,0))) с N = 2^p+3 листьями, строка
   x* = N-1 (z = N-2 = 2^p+1, кандидаты {1..2^p}). Прямой перебор
   цепочек: companion-валидные подмножества Y, блоки которых
   {(y_i, y_{i+1}-1)} ∪ {(y_k, 2^p)} образуют разбиение из C(U_p)
   (structural interface). Число различных интерфейсов обязано быть
   3, 10, 61, 1648 для p = 1..4 (прямая проверка коллеги).
4. Интерфейсов >= 2^{(N-3)/4}.

Без тяжёлых переборов: p <= 4 (подмножества <= 2^16).
"""
from __future__ import annotations

import sys
from itertools import combinations

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")

import r1_witness_dp as dp

FAILS = []


def fail(msg):
    FAILS.append(msg)
    print("FAIL:", msg, flush=True)


def balanced(lo, hi):
    if lo == hi:
        return None
    mid = (lo + hi + 1) // 2
    return (mid, balanced(lo, mid - 1), balanced(mid, hi))


def node_interval(t, lo, hi):
    return (lo, hi)


def gen_T(t, lo, hi):
    """Полные разбиения интервала узла на его подузлы/листья."""
    if t is None:
        return {frozenset({(lo, hi)})}
    k, L, R = t
    out = {frozenset({(lo, hi)})}
    for a in gen_T(L, lo, k - 1):
        for b in gen_T(R, k, hi):
            out.add(frozenset(set(a) | set(b)))
    return out


def gen_C(t, lo, hi):
    """Suffix-разбиения: {[U]} ∪ C(B) ∪ C(A)·T(B)."""
    if t is None:
        return {frozenset({(lo, hi)})}
    k, L, R = t
    out = {frozenset({(lo, hi)})}
    out |= gen_C(R, k, hi)
    tb = gen_T(R, k, hi)
    for c in gen_C(L, lo, k - 1):
        for t2 in tb:
            out.add(frozenset(set(c) | set(t2)))
    return out


def explicit_tree(p):
    n = 2 ** p + 3
    tail = (n - 1, None, None)
    r = (2 ** p + 1, balanced(1, 2 ** p), tail)
    return (1, None, r)


def count_interfaces_row(p, tree, x, C_set):
    """Прямой перебор цепочек строки x; interface = блоки цепочки,
    засчитываются цепочки с блоками в C_set."""
    n = 2 ** p + 3
    z = n - 2                      # = 2^p + 1
    cells = set()
    dp.tree_cells(tree, 0, n - 1, cells)
    rows = dp.canonical_rows(cells, n)
    base_cells = set(cells)
    cands = list(range(1, z))
    interfaces = set()
    raw = 0
    for r in range(0, len(cands) + 1):
        for Y in combinations(cands, r):
            chain = list(Y)
            blocks = []
            ok = True
            for i, y in enumerate(chain):
                nxt = chain[i + 1] if i + 1 < len(chain) else z
                blk = (y, nxt - 1)
                if nxt - 1 != y and (y, nxt - 1) not in base_cells:
                    ok = False
                    break
                blocks.append(blk)
            if not ok:
                continue
            raw += 1
            part = frozenset(blocks)
            if part in C_set:
                interfaces.add(part)
    return len(interfaces), raw


def main():
    t, c = {0: 1}, {0: 1}
    for p in range(1, 7):
        t[p] = 1 + t[p - 1] ** 2
        c[p] = 1 + c[p - 1] * (1 + t[p - 1])
    want = {1: 3, 2: 10, 3: 61, 4: 1648}
    for p in (1, 2, 3, 4):
        if c[p] != want[p]:
            fail(f"рекурсия c_{p}={c[p]} != {want[p]}")
    for p in (2, 3, 4, 5, 6):
        if c[p] < 2 ** (2 ** (p - 2)):
            fail(f"оценка c_{p}={c[p]} < 2^2^{p-2}")
    if FAILS:
        return 1
    print(f"п.1: t={ [t[p] for p in range(1,5)] }, "
          f"c={ [c[p] for p in range(1,5)] }: OK", flush=True)

    for p in (1, 2, 3, 4):
        UT = gen_T(balanced(1, 2 ** p), 1, 2 ** p)
        UC = gen_C(balanced(1, 2 ** p), 1, 2 ** p)
        if len(UT) != t[p] or len(UC) != c[p]:
            fail(f"п.2 p={p}: |T|={len(UT)} (t={t[p]}), "
                 f"|C|={len(UC)} (c={c[p]})")
            continue
        got, raw = count_interfaces_row(p, explicit_tree(p), n - 1, UC)
        if got != want[p]:
            fail(f"п.3 p={p}: интерфейсов {got} (raw {raw}), "
                 f"ожидается {want[p]}")
            continue
        n = 2 ** p + 3
        bound = 2 ** ((n - 3) // 4)
        if got < bound:
            fail(f"п.4 p={p}: {got} < {bound}")
            continue
        print(f"п.2-4 (p={p}, N={n}): |T|={len(UT)}, |C|={len(UC)}, "
              f"интерфейсов {got} (raw-цепочек {raw}), >= {bound}: OK",
              flush=True)
    if FAILS:
        return 1
    print("\nИТОГ: split-генерация даёт t_p/c_p; экспоненциальный "
          "structural interface подтверждён: 3, 10, 61, 1648.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
