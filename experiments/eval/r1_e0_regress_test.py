"""Задание (7): регрессии §3.10 (доп.), §3.11 (signatures), §3.12 ((E0)).

§3.12.4 постоянный внезональный regression:
  b=(0,2,2,0,0,0), chi={1}, H=4, rows (1,3,5,13,29,45):
  оптимальный exact-размер 10, B_T=8, k=2, canonical outputs
  (0,3,4,5,5,4), K=1, C=8, минимальный untagged-размер при H равен 10
  (не C). Опровергает распространение K=k вне зоны, не (E0).

§3.12.1: для КАЖДОЙ малой сети M, T=T(M) и каждого выхода x:
  o_x(M_T) - o_x(M) <= k_x + sigma_T(x).

§3.12.2/3 (N=4,5,6 {0,1,2}, N=6 {0,1}): для оптимальных tagged
  exact-сетей с gap=0 и tagged-последним выходом: B_T, k, K=E_T-H,
  знак K-k; зональность = (min untagged размер при задержке <= H) == C.
  Искомый контрпример к (E0): ЗОНАЛЬНАЯ конфигурация с K > k.

§3.11: signatures цепочек на источниках 1..m: нормализованный R
  (недиагональные companions без корня [1,m]); signature(R) =
  {S : R subset Nodes(S)}; для m=2..8 ожидается 1,3,7,15,31,63,127
  различных R. Gap-кодирование: внутренние gaps восстанавливают R как
  maximal consecutive runs. Separating trees на малых парах.

§3.10 доп.: строка x=N-2 (равно как N-1) даёт 3,10,61,1648.
"""
from __future__ import annotations

import sys
from fractions import Fraction
from itertools import combinations, product

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")

from fronts.cellmap import all_networks
from fronts.cellmap.model import evaluate_rows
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


# ------------------------------------------------------------- §3.12.4

def test_permanent_nonzonal():
    # Исправленная формулировка (коллега): augmentation-сеть M и её
    # каноническая база M_T проверяются РАЗДЕЛЬНО.
    n = 6
    b = (0, 2, 2, 0, 0, 0)
    chi_bits = 1 << 1
    H = 4
    rowsM = (1, 3, 5, 13, 29, 45)      # M: выходы (0,3,4,4,4,4)
    rowsT = (1, 3, 5, 9, 25, 45)       # M_T: выходы (0,3,4,5,5,4)
    costM, outsM, _ = evaluate_rows(list(rowsM), b)
    costT, outsT, _ = evaluate_rows(list(rowsT), b)
    f = int(equality_zone(tuple(Fraction(v) for v in b),
                          with_witnesses=False)["f"])
    C = f - H
    s_tag = None
    for r2 in all_networks(n):
        c2 = sum(r.bit_count() - 1 for r in r2)
        gl, _ = bf.tagged_delay(bf.tagged_replay_masks(r2, b), chi_bits, n)
        if gl == (H, 1):
            if s_tag is None or c2 < s_tag:
                s_tag = c2
    s_un = None
    for r2 in all_networks(n):
        c2 = sum(r.bit_count() - 1 for r in r2)
        _, o2, _ = evaluate_rows(list(r2), b)
        if max(o2) <= H:
            if s_un is None or c2 < s_un:
                s_un = c2
    # M = M_T + {(3,2),(4,2)}, последнее дерево сохраняется
    extra = [(3, 2), (4, 2)]
    built = list(rowsT)
    for (x, y) in extra:
        built[x] |= 1 << y
    same_net = tuple(built) == rowsM
    tc = last_tree_cells(cells_of(rowsM), n)
    cellsT = set()
    dp.tree_cells(None, 0, -1, cellsT) if False else None
    from tree_hypothesis import gen_trees
    rowsTcanon = dp.canonical_rows(set(tc), n)
    bT = sum(r.bit_count() - 1 for r in rowsTcanon)
    k = costM - bT
    K = max(outsT) - H
    checks = [
        ("outputs(M) == (0,3,4,4,4,4)", tuple(outsM) == (0, 3, 4, 4, 4, 4)),
        ("outputs(M_T) == (0,3,4,5,5,4)",
         tuple(outsT) == (0, 3, 4, 5, 5, 4)),
        ("M == M_T + {(3,2),(4,2)}", same_net),
        ("размер M == 10", costM == 10),
        ("B_T == 8", bT == 8),
        ("k == 2", k == 2),
        ("K == 1", K == 1),
        ("C == 8", C == 8),
        ("min untagged at H == 10 (не C)", s_un == 10),
        ("оптимальный tagged exact == 10", s_tag == 10),
    ]
    bad = [name for name, ok in checks if not ok]
    if bad:
        fail(f"§3.12.4: {bad}; outsM={tuple(outsM)} outsT={tuple(outsT)} "
             f"B_T={bT} k={k} K={K} C={C} s_un={s_un} s_tag={s_tag}")
        return
    print("§3.12.4 (внезональный regression): OK (M и M_T раздельно; "
          "M=M_T+{(3,2),(4,2)}; size=10, B_T=8, k=2, K=1, "
          "min_untagged=10!=C=8)", flush=True)


# ------------------------------------------------------------- §3.12.1

def test_prefix_slack(nspaces=((4, (0, 1, 2)), (5, (0, 1, 2)),
                               (6, (0, 1)))):
    for n, values in nspaces:
        nets = all_networks(n)
        checked = 0
        for b in product(values, repeat=n):
            b = tuple(int(v) for v in b)
            fs = [int(b[0])]
            for x in range(1, n):
                fs.append(int(equality_zone(
                    tuple(Fraction(v) for v in b[:x + 1]),
                    with_witnesses=False)["f"]))
            for rows in nets:
                cells = cells_of(rows)
                try:
                    tc = last_tree_cells(cells, n)
                except AssertionError:
                    continue
                rowsT = dp.canonical_rows(set(tc), n)
                _, outsM, _ = evaluate_rows(list(rows), b)
                _, outsT, _ = evaluate_rows(list(rowsT), b)
                k_all = sum((rows[x] & ~rowsT[x]).bit_count()
                            for x in range(n))
                if k_all == 0:
                    continue        # M == M_T, неравенство тривиально
                for x in range(n):
                    cells_tx = sum(
                        (rowsT[u] & ((1 << (u + 1)) - 1)).bit_count() - 1
                        for u in range(x + 1))
                    sig = cells_tx + outsT[x] - fs[x]
                    kx = sum((rows[u] & ~rowsT[u]).bit_count()
                             for u in range(x + 1))
                    if outsT[x] - outsM[x] > kx + sig:
                        fail(f"prefix slack n={n} b={b} rows={rows} x={x}: "
                             f"{outsT[x]}-{outsM[x]} > {kx}+{sig}")
                        return
                    checked += 1
        print(f"§3.12.1 (prefix slack, n={n}): OK "
              f"({checked} проверок выходов)", flush=True)


# ------------------------------------------------------- §3.12.2/3

def scan_e0(n, values, tag, stats, violations):
    nets = all_networks(n)
    for b in product(values, repeat=n):
        b = tuple(int(v) for v in b)
        f = int(equality_zone(tuple(Fraction(v) for v in b),
                              with_witnesses=False)["f"])
        h_lo = max(b) + 1
        h_hi = f - (n - 1)
        if h_lo > h_hi:
            continue
        pre = []
        for rows in nets:
            cost = sum(r.bit_count() - 1 for r in rows)
            pairs = bf.tagged_replay_masks(rows, b)
            ml = max(p[0] for p in pairs)
            pre.append((cost, ml, pairs, rows))
        for H in range(h_lo, h_hi + 1):
            C = f - H
            s_tag = None
            opt = []
            s_un = None
            for cost, ml, pairs, rows in pre:
                if ml <= H and (s_un is None or cost < s_un):
                    s_un = cost
                gl, last = bf.tagged_delay(pairs, 0, n) if False else \
                    (None, None)
                gl, last = bf.tagged_delay(pairs, 0, n)
            # tagged-разбор для каждой пометки отдельно (ниже)
            for chi_bits in range(1 << n):
                s_tag = None
                opt = []
                for cost, ml, pairs, rows in pre:
                    gl, last = bf.tagged_delay(pairs, chi_bits, n)
                    if gl == (H, 1):
                        if s_tag is None or cost < s_tag:
                            s_tag = cost
                            opt = [(cost, rows, last)]
                        elif cost == s_tag:
                            opt.append((cost, rows, last))
                if s_tag is None or s_tag <= C:
                    continue
                zonal = (s_un == C)
                for cost, rows, last in opt:
                    if last != (H, 1):
                        continue    # нужен tagged-последний выход
                    cells = cells_of(rows)
                    tc = last_tree_cells(cells, n)
                    rowsT = dp.canonical_rows(set(tc), n)
                    bT = sum(r.bit_count() - 1 for r in rowsT)
                    k = cost - bT
                    eT = max(evaluate_rows(list(rowsT), b)[1])
                    kk = (eT - H) - k
                    stats[("zonal" if zonal else "nonzonal",
                           1 if kk > 0 else 0)] += 1
                    if zonal and kk > 0:
                        violations.append({
                            "n": n, "b": list(b), "chi_bits": chi_bits,
                            "H": H, "C": C, "size": cost, "B_T": bT,
                            "k": k, "K": eT - H,
                            "rows_hex": [hex(r) for r in rows]})
                    if kk == 0:
                        stats[("eq" if zonal else "eq_nonz",)] += 1


def test_e0_small(stats, violations):
    from collections import defaultdict
    st = defaultdict(int)
    scan_e0(4, (0, 1, 2), "N4_012", st, violations)
    scan_e0(5, (0, 1, 2), "N5_012", st, violations)
    scan_e0(6, (0, 1, 2), "N6_012", st, violations)
    scan_e0(6, (0, 1), "N6_01", st, violations)
    stats.update(st)


# ------------------------------------------------------------- §3.11

def norm_R(Y, m):
    """Нормализованный набор цепочки Y (sorted subset of 1..m):
    недиагональные companion-блоки без корня [1,m]."""
    ys = sorted(Y)
    R = set()
    for i, y in enumerate(ys):
        nxt = ys[i + 1] if i + 1 < len(ys) else m + 1
        if nxt - 1 == y:
            continue
        blk = (y, nxt - 1)
        if blk != (1, m):
            R.add(blk)
    return frozenset(R)


def test_signatures():
    want = {m: 2 ** (m - 1) - 1 for m in range(2, 9)}
    for m in range(2, 9):
        Rs = set()
        for r in range(1, m + 1):
            for Y in combinations(range(1, m + 1), r):
                Rs.add(norm_R(Y, m))
        if len(Rs) != want[m]:
            fail(f"§3.11 m={m}: signatures {len(Rs)}, ожидается {want[m]}")
            return
    print("§3.11 (signatures 1,3,7,15,31,63,127): OK", flush=True)
    # gap-кодирование (лемма 10): интервалу [l,r] сопоставлены
    # внутренние gap-индексы {l..r-1} из вселенной {1..m-1}; объединение
    # восстанавливает R как maximal consecutive runs; полный набор
    # соответствует удалённому корню [1,m] и исключается.
    def encode(R, m):
        gs = set()
        for (l, r) in R:
            gs.update(range(l, r))
        return frozenset(gs)

    def decode(gs, m):
        if gs == frozenset(range(1, m)):
            return None            # удалённый корень
        runs = []
        cur = None
        for i in sorted(range(1, m)):
            if i in gs:
                cur = i if cur is None else cur
                runs.append(cur) if False else None
        # maximal consecutive runs
        out = []
        i = 1
        while i < m:
            if i in gs:
                a = i
                while i < m and i in gs:
                    i += 1
                out.append((a, i))
            else:
                i += 1
        return frozenset(out)
    for m in (2, 3, 4, 5, 6, 7, 8):
        for r in range(1, m + 1):
            for Y in combinations(range(1, m + 1), r):
                R = norm_R(Y, m)
                g = encode(R, m)
                if decode(g, m) != R:
                    fail(f"§3.11 gap round-trip m={m} R={set(R)} g={set(g)}")
                    return
    print("§3.11 (gap-кодирование, round-trip по лемме 10): OK",
          flush=True)


# ------------------------------------------------------ §3.10 доп.

def test_chain_row_n2(p_check=(1, 2, 3, 4)):
    import r1_chain_regress_test as ch
    for p in p_check:
        UC = ch.gen_C(ch.balanced(1, 2 ** p), 1, 2 ** p)
        got, _ = ch.count_interfaces_row(p, ch.explicit_tree(p),
                                         2 ** p + 2, UC)
        want = {1: 3, 2: 10, 3: 61, 4: 1648}[p]
        if got != want:
            fail(f"§3.10 x=N-2 p={p}: {got} != {want}")
            return
    print("§3.10 (строка x=N-2: 3,10,61,1648): OK", flush=True)


def main():
    t0 = __import__("time").time()
    test_permanent_nonzonal()
    test_signatures()
    test_chain_row_n2()
    test_prefix_slack(((4, (0, 1, 2)), (5, (0, 1))))
    stats = {}
    violations = []
    test_e0_small(stats, violations)
    print(f"E0 small scan: stats={stats}, нарушений (zonal, K>k): "
          f"{len(violations)}", flush=True)
    for v in violations[:5]:
        fail(f"E0 VIOLATION: {v}")
    print(f"\nвремя {__import__('time').time()-t0:.0f}s; FAILS={len(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
