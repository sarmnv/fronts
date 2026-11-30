"""Ламинарный скелет требований (лемма 7, задание (5)).

Для ламинарного семейства внутренних интервалов R:
  build_skeleton(R, n)   -- родитель = минимальный строго содержащий
                            required interval; корень [0,n-1] (виртуальный
                            корень, если R не покрывает всё).
  complete_skeleton(R, forbids, n) -- конструктивное достраивание (лемма 7):
                            дети интервала = его максимальные собственные
                            required подинтервалы (слева направо); свободные
                            промежутки между ними и до концов последовательно
                            соединяются промежуточными бинарными вершинами.
                            Запрещённые интервалы не используются ни как
                            required, ни как промежуточные вершины.
                            Возвращает дерево (k,L,R) над [0,n-1] или None
                            при блокировке запретами.

Numeric summaries (D_I, gamma_I, theta_I) присоединяются к тем же
split-переходам -- интерфейс для будущего stack-DP: split-переходы
complete_skeleton совпадают с вершинами итогового дерева.

Differential: 900 случайных ламинарных скелетов N<=10 (независимая
проверка конструкции леммы 7): итоговое дерево содержит все required
интервалы; для сертификатов k<=2 с accepting деревом -- достраивание с
запретами успешно и даёт дерево, избегающее запретов.
"""
from __future__ import annotations

import sys

sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")

BOT = None


def build_skeleton(R, n):
    """Родительская структура ламинарного семейства.

    Возвращает (parent, roots): parent[interval] = минимальный строго
    содержащий required interval (или None для верхнего уровня);
    roots -- интервалы верхнего уровня (возможно несколько; вызывающая
    сторона добавляет корень [0,n-1])."""
    R = sorted(set(R))
    parent = {}
    for iv in R:
        cand = [w for w in R
                if w[0] <= iv[0] and w[1] >= iv[1] and w != iv]
        # строгое вложение
        cand = [w for w in cand
                if w[0] < iv[0] or w[1] > iv[1]]
        if cand:
            # минимальный строго содержащий
            best = min(cand, key=lambda w: (w[1] - w[0]))
            parent[iv] = best
    tops = [iv for iv in R if iv not in parent]
    return parent, tops


def children_map(R, parent, tops):
    ch = {}
    for iv in R:
        p = parent.get(iv)
        if p is not None:
            ch.setdefault(p, []).append(iv)
    for iv in R:
        ch.setdefault(iv, [])
        ch[iv].sort()
    ch[None] = sorted(tops)      # верхний уровень -- дети корня
    return ch


def _gap_tree(lo, hi, forbids, memo):
    """Любое бинарное дерево над [lo,hi], все вершины вне forbids;
    None при блокировке. Жадный перебор сплитов с мемоизацией."""
    if lo == hi:
        return None
    if (lo, hi) in memo:
        return memo[(lo, hi)]
    res = None
    # предпочитаем крайние сплиты (гребни), при блокировке -- вглубь
    order = ([lo + 1, hi] + list(range(lo + 2, hi)))
    for k in order:
        if k > hi:
            continue
        L = _gap_tree(lo, k - 1, forbids, memo)
        if L is None and lo != k - 1:
            continue
        R = _gap_tree(k, hi, forbids, memo)
        if R is None and k != hi:
            continue
        res = (k, L, R)
        break
    memo[(lo, hi)] = res
    return res


def _fill_gap(lo, hi, forbids, memo):
    """Дерево над [lo,hi] без внутренних required; избегаем запреты
    (включая саму вершину (lo,hi))."""
    if (lo, hi) in forbids and lo != hi:
        return None
    return _gap_tree(lo, hi, forbids, memo)


def complete_skeleton(R, forbids, n):
    """Достраивание ламинарного скелета до полного дерева (лемма 7).

    Запрещённые интервалы не используются ни как required, ни как
    промежуточные вершины. None при блокировке."""
    R = set(R)
    if R & set(forbids):
        return None
    parent, tops = build_skeleton(R, n)
    ch = children_map(R, parent, tops)
    memo = {}

    def build(lo, hi, node):
        """Дерево над [lo,hi], содержащее вершину node (если не None)
        и все её required подинтервалы."""
        kids = ch.get(node, [])
        # элементы: ('req', interval) | ('gap', lo, hi)
        parts = []
        cur = lo
        for (a, b) in kids:
            if a > cur:
                parts.append(("gap", cur, a - 1))
            parts.append(("req", (a, b)))
            cur = b + 1
        if cur <= hi:
            parts.append(("gap", cur, hi))
        # достроить каждую часть
        built = []
        for p in parts:
            if p[0] == "req":
                (a, b) = p[1]
                t = build(a, b, p[1])
                if t is None and a != b:
                    return None
            else:
                _, g_lo, g_hi = p
                if g_lo == g_hi:
                    t = None
                else:
                    t = _fill_gap(g_lo, g_hi, forbids, memo)
                    if t is None:
                        return None
            built.append((p, t))
        # слияние с промежуточными вершинами; running-union не должны
        # быть запрещены. Пробуем слева-направо, при блокировке --
        # справа-налево (вершина-запрет типа (0,x) обходится
        # право-якорным слиянием: required-интервал уходит в левого
        # ребёнка право-расширяющейся цепи).
        def merge(direction):
            seq = built if direction == "L" else list(reversed(built))
            acc_lo = acc_hi = None
            acc_t = None
            first = True
            for (p, t) in seq:
                if p[0] == "req":
                    p_lo, p_hi = p[1]
                else:
                    _, p_lo, p_hi = p
                if first:
                    acc_lo, acc_hi, acc_t = p_lo, p_hi, t
                    first = False
                    continue
                merged = (min(acc_lo, p_lo), max(acc_hi, p_hi))
                if merged in forbids:
                    return None
                # левый операнд -- аккумулятор при L, part при R-реверсе
                if direction == "L":
                    acc_t = (p_lo, acc_t, t)
                else:
                    acc_t = (acc_lo, t, acc_t)
                acc_lo, acc_hi = merged
            return acc_t
        acc_t = merge("L")
        if acc_t is None:
            acc_t = merge("R")
        if acc_t is None:
            return None
        if node is not None:
            if (lo, hi) != node:
                return None
        return acc_t

    return build(0, n - 1, None)


def tree_cells_of(t, lo, hi, acc):
    if t is None:
        return
    k, L, R = t
    acc.add((lo, hi))
    tree_cells_of(L, lo, k - 1, acc)
    tree_cells_of(R, k, hi, acc)


# ---------------------------------------------------- differential

def _tests():
    import random
    from tree_hypothesis import gen_trees
    rng = random.Random(41)
    fails = 0
    # 900 случайных ламинарных семейств N<=10: случайное дерево +
    # случайное подмножество его внутренних интервалов (ламаринарно по
    # построению) -- итоговое дерево обязано содержать все required.
    done = 0
    for trial in range(900):
        n = rng.randint(2, 10)
        trees = gen_trees(0, n - 1)
        t = trees[rng.randrange(len(trees))]
        allcells = set()
        tree_cells_of(t, 0, n - 1, allcells)
        internal = [c for c in allcells if c[0] != c[1]]
        R = {c for c in internal if rng.random() < 0.5}
        tree = complete_skeleton(R, set(), n)
        if tree is None:
            print("FAIL: достраивание не удалось без запретов:", R)
            fails += 1
            break
        got = set()
        tree_cells_of(tree, 0, n - 1, got)
        if not R <= got:
            print("FAIL: дерево не содержит R:", R - got)
            fails += 1
            break
        done += 1
    print(f"DS1 (лемма 7, {done} случайных скелетов):",
          "OK" if fails == 0 else "FAIL", flush=True)
    # запреты: запрещённая required -> отказ; запрет вне скелета -> ок
    R = {(0, 3), (1, 2)}
    if complete_skeleton(R, {(0, 3)}, 4) is not None:
        print("FAIL: запрещённая required не отклонена")
        fails += 1
    t = complete_skeleton(R, {(2, 3)}, 4)
    if t is not None:
        got = set()
        tree_cells_of(t, 0, n - 1, got)
        if (2, 3) in got:
            print("FAIL: запрещённая промежуточная вершина использована")
            fails += 1
    print("DS2 (запреты):", "OK" if fails == 0 else "FAIL", flush=True)
    # DS3: для всех принимаемых сертификатов k<=2 (конструируемые пары,
    # n=5 {0,1}) скелет с запретами достраивается успешно, содержит R
    # и избегает запретов.
    import r1_witness_dp as dp
    from r1_scalar_cert_test import cert_of_pair
    from itertools import combinations, product
    from fractions import Fraction
    from fronts.cellmap.model import valid_row
    from lift_search import cells_of_tree
    from check_lemma_L import last_tree_cells, cells_of
    n = 5
    checked = 0
    for b in product((0, 1), repeat=n):
        b = tuple(int(v) for v in b)
        for chi_bits in range(1 << n):
            chi = {v for v in range(n) if (chi_bits >> v) & 1}
            for t in dp.gen_trees(0, n - 1) if hasattr(dp, "gen_trees") \
                    else __import__("tree_hypothesis").gen_trees(0, n - 1):
                cells0 = set()
                tree_cells_of(t, 0, n - 1, cells0)
                rows = dp.canonical_rows(cells0, n)
                tc = frozenset(cells0)
                cand = [(u, x) for x in range(1, n)
                        for u in range(1, x)
                        if not (rows[x] >> u) & 1]
                for c1, c2 in combinations(cand, 2):
                    rows2 = list(rows)
                    for (u, x) in (c1, c2):
                        rows2[x] |= 1 << u
                    for x in set(c[1] for c in (c1, c2)):
                        if not valid_row(rows2, x, rows2[x]):
                            break
                    else:
                        try:
                            if last_tree_cells(cells_of(rows2), n) != tc:
                                continue
                        except AssertionError:
                            continue
                        tg2, _ = dp.tagged_replay(rows2, b, chi)
                        if max(tg2)[1] != 1:
                            continue
                        cert = cert_of_pair(rows, tc, c1, c2, n)
                        if cert is None or not check_laminar_local(
                                cert["req"]):
                            continue
                        bT = sum(r.bit_count() - 1 for r in rows)
                        w = dp.build_witness_B2(
                            b, chi_bits, tg2[n - 1][0], bT, n, cert,
                            max(tg2))
                        if w is None:
                            continue
                        checked += 1
                        tree = complete_skeleton(
                            set(cert["req"].values()), cert["forbids"], n)
                        if tree is None:
                            print("FAIL DS3: скелет не достроен:",
                                  cert["req"], cert["forbids"])
                            fails += 1
                            break
                        got = set()
                        tree_cells_of(tree, 0, n - 1, got)
                        if (not set(cert["req"].values()) <= got
                                or got & set(cert["forbids"])):
                            print("FAIL DS3: скелетное дерево невалидно")
                            fails += 1
                            break
                if fails:
                    break
            if fails:
                break
        if fails:
            break
    print(f"DS3 (скелет для принимаемых k<=2, {checked} случаев):",
          "OK" if fails == 0 else "FAIL", flush=True)
    return fails


def check_laminar_local(req):
    ivals = list(req.values())
    for i in range(len(ivals)):
        for j in range(i + 1, len(ivals)):
            a, bb = ivals[i], ivals[j]
            lo, hi = max(a[0], bb[0]), min(a[1], bb[1])
            if lo <= hi and not (a[0] >= bb[0] and a[1] <= bb[1]
                                 or bb[0] >= a[0] and bb[1] <= a[1]):
                return False
    return True


if __name__ == "__main__":
    sys.exit(1 if _tests() else 0)
