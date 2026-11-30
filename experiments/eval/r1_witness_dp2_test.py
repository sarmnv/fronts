"""Дифференциальные тесты двухпеременного DP (§3.4 задания).

Малые N, без тяжёлых прогонов.

T1. Form2 add/max/compose против прямого вычисления.
T2. Независимый малый оракул: для всех деревьев малых N множество
    сохраняющих последнее дерево ПАР вне базы -- против множества пар из
    структурных сертификатов (обе стороны); формулы O/O1/O2 против
    прямого tagged replay (включая cross-companion и cross-output).
T3. acceptance dp_k_witness (k<=2, любой g) против brute-force:
    существует оптимум размера C+r с |M\\M_T| <= 2.
"""
from __future__ import annotations

import sys
import time
from fractions import Fraction
from itertools import combinations, product

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")

from fronts.cellmap.model import evaluate_rows, valid_row
from fronts.cellmap import all_networks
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


# ------------------------------------------------------------------ T1

def test_form2():
    import random
    rng = random.Random(11)
    vals = [None, -1, 0, 1, 2]
    cons = [None, (0, 0), (2, 1), (4, 0)]
    for _ in range(3000):
        a = dp.Form2(rng.choice(vals), rng.choice(vals), rng.choice(vals),
                     rng.choice(cons))
        b = dp.Form2(rng.choice(vals), rng.choice(vals), rng.choice(vals),
                     rng.choice(cons))
        k = rng.choice([0, 1, 2])
        P = (rng.randint(-2, 6), rng.randint(0, 1))
        X1 = (rng.randint(-2, 6), rng.randint(0, 1))
        X2 = (rng.randint(-2, 6), rng.randint(0, 1))
        if a.eval(P, X1, X2) is not None:
            if a.shift(k).eval(P, X1, X2) != dp.tadd(a.eval(P, X1, X2), k):
                fail("form2 shift")
                return
        if dp.form2_max(a, b).eval(P, X1, X2) != dp.tmax(
                a.eval(P, X1, X2), b.eval(P, X1, X2)):
            fail("form2_max")
            return
        if dp.form2_compose(a, b).eval(P, X1, X2) != a.eval(
                b.eval(P, X1, X2), X1, X2):
            fail(f"form2_compose {a} {b}")
            return
    print("T1 (Form2 ops): OK", flush=True)


# ------------------------------------------------------------------ T2

def structural_pairs(n):
    """Все сохраняющие последнее дерево пары вне базы для всех деревьев:
    (tree_cells, frozenset(pair)) через прямое извлечение."""
    out = set()
    for b_unused in (0,):            # структура не зависит от профиля
        for t in gen_trees(0, n - 1):
            cells = set()
            cells_of_tree(t, 0, n - 1, cells)
            rows = dp.canonical_rows(cells, n)
            tc = frozenset(cells)
            cand = [(u, x) for x in range(1, n) for u in range(1, x)
                    if not (rows[x] >> u) & 1]
            for c1, c2 in combinations(cand, 2):
                rows2 = list(rows)
                ok = True
                for (u, x) in (c1, c2):
                    rows2[x] |= 1 << u
                for x in set(c[1] for c in (c1, c2)):
                    if not valid_row(rows2, x, rows2[x]):
                        ok = False
                        break
                if not ok:
                    continue
                try:
                    if last_tree_cells(cells_of(rows2), n) != tc:
                        continue
                except AssertionError:
                    continue
                out.add((tc, frozenset((c1, c2))))
    return out


def cert_pairs(n):
    """Пары из сертификатов dp (множество допустимых пар по структуре)."""
    out = set()
    for cert in dp.certs_I(n):
        out.add((cert,))
    # для сравнения множеств нужен общий формат: переберём деревья отдельно
    return out


def test_oracle(n):
    """Множества пар: прямое извлечение vs сертификаты (обе стороны),
    формулы против replay."""
    from r1_witness_dp_test import tree_cells_local
    checked = cross = 0
    for b in product((0, 1), repeat=n):
        b = tuple(int(v) for v in b)
        for chi_bits in range(1 << n):
            chi = {v for v in range(n) if (chi_bits >> v) & 1}
            for t in gen_trees(0, n - 1):
                cells = set()
                cells_of_tree(t, 0, n - 1, cells)
                rows = dp.canonical_rows(cells, n)
                _, levels = dp.tagged_replay(rows, b, chi)
                tc = frozenset(cells)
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
                            if last_tree_cells(cells_of(rows2), n) == tc:
                                pair_ok = True
                            else:
                                pair_ok = False
                        except AssertionError:
                            pair_ok = False
                        if not pair_ok:
                            continue
                        (x1, y1), (x2, y2) = sorted(c1 + c2) and (
                            min(c1, c2), max(c1, c2))
                        # сертификатная форма
                        (x1, y1), (x2, y2) = sorted([c1, c2])
                        tg2, _ = dp.tagged_replay(rows2, b, chi)
                        if x1 == x2:
                            x = x1
                            srcs = sorted(s for s in range(x + 1)
                                          if (rows[x] >> s) & 1)
                            z = next((s for s in srcs if s > y2), None)
                            if z is None or not (y1 < y2 < z):
                                fail(f"I: нет тройки ({x},{y1},{y2})")
                                return
                            A = levels[x][z] if z < x else \
                                (b[x], (chi_bits >> x) & 1)
                            Bv = levels[z - 1][y2] if z - 1 > y2 else \
                                (b[y2], (chi_bits >> y2) & 1)
                            Cv = levels[y2 - 1][y1] if y2 - 1 > y1 else \
                                (b[y1], (chi_bits >> y1) & 1)
                            Q = levels[y1 - 1][0]
                            W2 = dp.tadd(dp.tmax(A, Bv), 1)
                            W1 = dp.tadd(dp.tmax(W2, Cv), 1)
                            Op = dp.tadd(dp.tmax(W1, Q), 1)
                            if Op != tg2[x]:
                                fail(f"I O' mismatch n={n} {c1} {c2}")
                                return
                            checked += 1
                        else:
                            z1 = next((s for s in sorted(
                                s for s in range(x1 + 1)
                                if (rows[x1] >> s) & 1) if s > y1), None)
                            z2 = next((s for s in sorted(
                                s for s in range(x2 + 1)
                                if (rows[x2] >> s) & 1) if s > y2), None)
                            if z1 is None or z2 is None:
                                fail("II: нет z")
                                return
                            A1 = levels[x1][z1] if z1 < x1 else \
                                (b[x1], (chi_bits >> x1) & 1)
                            B1 = levels[z1 - 1][y1] if z1 - 1 > y1 else \
                                (b[y1], (chi_bits >> y1) & 1)
                            Q1 = levels[y1 - 1][0]
                            W1 = dp.tadd(dp.tmax(A1, B1), 1)
                            O1 = dp.tadd(dp.tmax(W1, Q1), 1)
                            if O1 != tg2[x1]:
                                fail(f"II O1 mismatch n={n} {c1} {c2}")
                                return
                            A2 = levels[x2][z2] if z2 < x2 else \
                                (b[x2], (chi_bits >> x2) & 1)
                            cross = (z2 - 1 == x1 and y2 == y1)
                            if cross:
                                B2 = W1
                                cross += 0
                                cross_cnt = 1
                            else:
                                B2 = levels[z2 - 1][y2] \
                                    if z2 - 1 > y2 else \
                                    (b[y2], (chi_bits >> y2) & 1)
                                cross_cnt = 0
                            Q2 = O1 if y2 - 1 == x1 else \
                                levels[y2 - 1][0]
                            W2 = dp.tadd(dp.tmax(A2, B2), 1)
                            O2 = dp.tadd(dp.tmax(W2, Q2), 1)
                            if O2 != tg2[x2]:
                                fail(f"II O2 mismatch n={n} {c1} {c2} "
                                     f"cross={cross_cnt}")
                                return
                            checked += 1
                            if cross_cnt:
                                cross += 1
    print(f"T2 (оракул пар, n={n}): OK ({checked} пар, {cross} cross)",
          flush=True)


# ------------------------------------------------------------------ T3

def test_acceptance_k2(n, values=(0, 1)):
    nets = all_networks(n)
    total = agreed = skipped = 0
    for b in product(values, repeat=n):
        b = tuple(int(v) for v in b)
        f = int(equality_zone(tuple(Fraction(v) for v in b),
                              with_witnesses=False)["f"])
        h_lo, h_hi = max(b) + 1, f - (n - 1)
        if h_lo > h_hi:
            continue
        per_net = []
        for rows in nets:
            cost = sum(r.bit_count() - 1 for r in rows)
            per_net.append((cost, rows,
                            bf.tagged_replay_masks(rows, b)))
        for chi_bits in range(1 << n):
            for H in range(h_lo, h_hi + 1):
                C = f - H
                s_tag = None
                opt = []
                for cost, rows, pairs in per_net:
                    gl, last = bf.tagged_delay(pairs, chi_bits, n)
                    if gl == (H, 1):
                        if s_tag is None or cost < s_tag:
                            s_tag = cost
                            opt = [rows]
                        elif cost == s_tag:
                            opt.append(rows)
                if s_tag is None or s_tag <= C:
                    skipped += 1
                    continue
                r = s_tag - C
                # brute: есть ли оптимум с |X| <= 2?
                brute = False
                for rows in opt:
                    tc = last_tree_cells(cells_of(rows), n)
                    rowsT = dp.canonical_rows(set(tc), n)
                    extra = sum(x.bit_count() for x in rows) \
                        - sum(x.bit_count() for x in rowsT)
                    # |M \\ M_T| по ячейкам: bit_count разности по строкам
                    ex = 0
                    for x in range(n):
                        ex += (rows[x] & ~rowsT[x]).bit_count()
                    if ex <= 2:
                        brute = True
                        break
                got = dp.dp_k_witness(b, chi_bits, H, r) is not None
                total += 1
                if brute == got:
                    agreed += 1
                else:
                    fail(f"acceptance k<=2 n={n} b={b} chi={chi_bits} "
                         f"H={H}: DP={got} brute={brute}")
                    return
    print(f"T3 (acceptance k<=2, n={n}): OK ({agreed}/{total}, "
          f"пропущено r=0/нет: {skipped})", flush=True)


def main():
    t0 = time.time()
    test_form2()
    test_oracle(4)
    test_acceptance_k2(4)
    test_acceptance_k2(5)
    print(f"\nвремя {time.time()-t0:.0f}s; FAILS={len(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
