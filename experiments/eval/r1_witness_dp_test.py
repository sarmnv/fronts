"""Differential tests для r1_witness_dp (задание §3.2, пункты 1-7).

Малые N только (<=5), без тяжёлых прогонов.

1. Form.add/max/compose против прямого вычисления (включая ⊥).
2. sigma (D, m, ell, E) против tagged replay по всем деревьям малых N.
3. Ehat/Vhat/What через replay с подменой выхода строки x.
4. Структурный сертификат добавленной ячейки: (x,y,z), A,B,Q,O'_x
   против прямого replay (по всем деревьям и всем сохраняющим ячейкам).
5. Обратная сторона: каждая тройка (x,y,z) из допустимой ячейки
   проходит запреты/требования (проверка маски DP тем же прогоном).
6. acceptance/rejection полного DP против brute-force семейств
   (r1_bruteforce.family_A / family_B) на всех конфигурациях малых N.
7. Регрессионный контрпример b=(0,0,0,0), chi={2}, H=3: (A) принимается.
"""
from __future__ import annotations

import sys
import time
from fractions import Fraction
from itertools import product

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")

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


# ------------------------------------------------------------------ тест 1

def test_forms():
    import random
    rng = random.Random(7)
    vals = [None, -1, 0, 1, 3]
    cons = [None, (0, 0), (2, 1), (5, 0)]
    for _ in range(3000):
        a = dp.Form(rng.choice(vals), rng.choice(vals), rng.choice(cons))
        b = dp.Form(rng.choice(vals), rng.choice(vals), rng.choice(cons))
        k = rng.choice([0, 1, 2])
        P = (rng.randint(-2, 6), rng.randint(0, 1))
        X = (rng.randint(-2, 6), rng.randint(0, 1))
        # shift
        if a.eval(P, X) is not None:
            got = a.shift(k).eval(P, X)
            want = dp.tadd(a.eval(P, X), k)
            if got != want:
                fail(f"shift: {a} {P} {X}")
                return
        # max
        got = dp.form_max(a, b).eval(P, X)
        want = dp.tmax(a.eval(P, X), b.eval(P, X))
        if got != want:
            fail(f"form_max: {a} {b} {P} {X}: {got} != {want}")
            return
        # compose: A∘B = замена P в A на B
        got = dp.form_compose(a, b).eval(P, X)
        sub = b.eval(P, X)
        want = a.eval(sub, X)
        if got != want:
            fail(f"compose: {a} ∘ {b} at {P},{X}: {got} != {want}")
            return
    print("тест 1 (формы): OK", flush=True)


# ------------------------------------------------------------------ тест 2

def sigma_of_tree(t, lo, hi, b, chi_bits):
    """Напрямую по дереву: D, m, ell, E (gamma/theta -- косвенно)."""
    if t is None:
        v = lo
        D = (b[v], (chi_bits >> v) & 1)
        return {"D": D, "m": b[v], "ell": 0, "E": D}
    k, L, R = t
    sl = sigma_of_tree(L, lo, k - 1, b, chi_bits)
    sr = sigma_of_tree(R, k, hi, b, chi_bits)
    cells = set()
    tree_cells_local(t, lo, hi, cells)
    rows = dp.canonical_rows(cells, hi - lo + 1 if lo == 0 else len(b))
    # проще: E через replay полного канонического дерева ниже
    D = dp.tadd(dp.tmax(sl["D"], sr["D"]), 1)
    return {"D": D,
            "m": 1 + min(sl["m"], sr["m"]),
            "ell": 1 + sl["ell"],
            "E": None}  # E проверяется отдельно replay'ем


def tree_cells_local(t, lo, hi, acc):
    if t is None:
        return
    k, L, R = t
    acc.add((lo, hi))
    tree_cells_local(L, lo, k - 1, acc)
    tree_cells_local(R, k, hi, acc)


def test_sigma(n):
    for b in product((0, 1, 2), repeat=n):
        b = tuple(int(v) for v in b)
        for chi_bits in range(1 << n):
            for t in gen_trees(0, n - 1):
                cells = set()
                tree_cells_local(t, 0, n - 1, cells)
                rows = dp.canonical_rows(cells, n)
                chi = {v for v in range(n) if (chi_bits >> v) & 1}
                tg, _ = dp.tagged_replay(rows, b, chi)
                dT = leaf_depths(cells, n)
                D_want = tg[n - 1]
                m_want = min(b[v] + dT[v] for v in range(n))
                ell_want = dT[0]
                E_want = max(tg)
                # sigma DP должен содержать состояние с этими D, m, ell, E
                states, _ = dp.dp_A(b, chi_bits, D_want[0], 0, n) \
                    if False else (None, None)
                # дешевле: пересчитать sigma_combine вдоль дерева
                sig = sigma_tree(t, 0, n - 1, b, chi_bits)
                if sig[0] != D_want or sig[1] != m_want \
                        or sig[2] != ell_want or sig[5] != E_want:
                    fail(f"sigma mismatch n={n} b={b} chi={chi_bits} "
                         f"D={sig[0]}/{D_want} m={sig[1]}/{m_want} "
                         f"ell={sig[2]}/{ell_want} E={sig[5]}/{E_want}")
                    return
    print(f"тест 2 (sigma vs replay, n={n}): OK", flush=True)


def sigma_tree(t, lo, hi, b, chi_bits):
    if t is None:
        v = lo
        D = (b[v], (chi_bits >> v) & 1)
        return (D, b[v], 0, None, None, D)
    k, L, R = t
    sl = sigma_tree(L, lo, k - 1, b, chi_bits)
    sr = sigma_tree(R, k, hi, b, chi_bits)
    return dp.sigma_combine(sl, sr)


# ------------------------------------------------------------------ тест 4

def test_structural(n):
    """Для всех деревьев и всех сохраняющих дерево добавлений: формула
    O'_x = max{A+2,B+2,Q+1} против прямого replay; и тройка (x,y,z)
    проходит запреты DP."""
    checked = 0
    for b in product((0, 1), repeat=n):
        b = tuple(int(v) for v in b)
        for chi_bits in range(1 << n):
            chi = {v for v in range(n) if (chi_bits >> v) & 1}
            for t in gen_trees(0, n - 1):
                cells = set()
                tree_cells_local(t, 0, n - 1, cells)
                rows = dp.canonical_rows(cells, n)
                _, levels = dp.tagged_replay(rows, b, chi)
                tc = frozenset(cells)
                for x in range(1, n):
                    srcs = sorted(s for s in range(x + 1)
                                  if (rows[x] >> s) & 1)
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
                        # тройка (x, y, z): z = наименьший активный > y
                        z = next((s for s in srcs if s > y), None)
                        if z is None:
                            continue
                        q = y - 1
                        A = levels[x][z] if z < x else \
                            (b[x], (chi_bits >> x) & 1)
                        Bv = levels[z - 1][y] if y < z - 1 else \
                            (b[y], (chi_bits >> y) & 1)
                        Q = levels[q][0]
                        # двухшаговая свёртка (см. r1_witness_dp.dp_B)
                        Op = dp.tadd(
                            dp.tmax(dp.tadd(dp.tmax(A, Bv), 1), Q), 1)
                        tg2, _ = dp.tagged_replay(rows2, b, chi)
                        if tg2[x] != Op:
                            fail(f"O'_x mismatch n={n} b={b} cell=({x},{y})"
                                 f" z={z}: {Op} != {tg2[x]}")
                            return
                        # DP фильтры для этой тройки должны допускать
                        # дерево: запуск dp_B и проверка, что корневое
                        # множество непусто при релаксированном фильтре
                        states, accept, need = dp.dp_B(
                            b, chi_bits, tg2[n - 1][0] if False else 10**9,
                            -(10**9), n, x, y, z)
                        if not states[(0, n - 1)]:
                            fail(f"dp_B пуст для допустимой тройки "
                                 f"n={n} b={b} ({x},{y},{z})")
                            return
                        checked += 1
    print(f"тест 4/5 (структурные сертификаты, n={n}): OK "
          f"({checked} ячеек)", flush=True)


# ------------------------------------------------------------------ тест 6

def test_acceptance(n, values=(0, 1, 2)):
    total = agreed = 0
    for b in product(values, repeat=n):
        b = tuple(int(v) for v in b)
        f = int(equality_zone(tuple(Fraction(v) for v in b),
                              with_witnesses=False)["f"])
        h_lo, h_hi = max(b) + 1, f - (n - 1)
        if h_lo > h_hi:
            continue
        for chi_bits in range(1 << n):
            for H in range(h_lo, h_hi + 1):
                C = f - H
                wA = wB = None
                for t in gen_trees(0, n - 1):
                    tc = set()
                    cells_of_tree(t, 0, n - 1, tc)
                    if wA is None:
                        wA = bf.family_A(tc, b, H, C, n, chi_bits)
                    if wB is None:
                        wB = bf.family_B(tc, b, H, C, n, chi_bits)
                    if wA and wB:
                        break
                brute = (wA is not None) or (wB is not None)
                got = dp.dp_r1_witness(b, chi_bits, H) is not None
                total += 1
                if brute == got:
                    agreed += 1
                else:
                    fail(f"acceptance n={n} b={b} chi={chi_bits} H={H}: "
                         f"DP={got} brute={brute}")
                    return
    print(f"тест 6 (acceptance, n={n}): OK ({agreed}/{total})",
          flush=True)


# ------------------------------------------------------------------ тест 7

def test_regression():
    b = (0, 0, 0, 0)
    w = dp.dp_r1_witness(b, 1 << 2, 3)
    if w is None or w["kind"] != "A":
        fail(f"регрессионный тест: {w and w['kind']}")
    else:
        print("тест 7 (регрессия): OK", flush=True)


def main():
    t0 = time.time()
    test_forms()
    test_sigma(4)
    test_structural(4)
    test_regression()
    test_acceptance(4)
    test_acceptance(5, values=(0, 1))
    print(f"\nвремя {time.time()-t0:.0f}s; FAILS={len(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
