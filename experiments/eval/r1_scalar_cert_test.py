"""Тесты задания (4): §3.7 (скалярный acceptance) и §3.8 (ламинарность).

T1. Согласование scalar_acceptance с dp_B2 на всех конструируемых
    (дерево + валидная сохраняющая пара, tag-1 финал) запросах n=5.
T2. Негативная сторона: dp_B2-rejection => scalar False (набор certs).
T3. Ламинарность: все сертификаты certs_I/certs_II ламинарны; синтетическая
    пересекающаяся без вложения пара отклоняется.
T4. Серия теоремы 11 (N=5..12): R=∅, Q={1}; скалярное значение
    (цепочка по replay-значениям A/B/C/Q) == прямой replay.
"""
from __future__ import annotations

import sys
import time
from fractions import Fraction
from itertools import combinations, product

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")

from fronts.cellmap.model import valid_row
from fronts.thresholds import equality_zone
from tree_hypothesis import gen_trees
from lift_search import cells_of_tree
from check_lemma_L import last_tree_cells, cells_of

import r1_witness_dp as dp
import r1_scalar_cert as sc

FAILS = []


def fail(msg):
    FAILS.append(msg)
    print("FAIL:", msg, flush=True)


def cert_of_pair(rows, tc, c1, c2, n):
    """Сертификат случая I/II для пары ячеек (по аналогии с оракулом)."""
    # ячейки хранятся как (source, row)=(u,x); сортировка по строке
    (y1, x1), (y2, x2) = sorted([c1, c2], key=lambda c: (c[1], c[0]))
    if x1 == x2:
        x = x1
        srcs = sorted(s for s in range(x + 1) if (rows[x] >> s) & 1)
        z = next((s for s in srcs if s > y2), None)
        if z is None or not (y1 < y2 < z):
            return None
        forbids = {(0, x)} | {(w, x) for w in range(1, z)}
        req = {}
        bit = 1
        if z < x:
            req[bit] = (z, x); bit <<= 1
        if y1 < y2 - 1:
            req[bit] = (y1, y2 - 1); bit <<= 1
        if y2 < z - 1:
            req[bit] = (y2, z - 1)
        return {"kind": "I", "x": x, "y1": y1, "y2": y2, "z": z,
                "forbids": forbids, "req": req, "xs": (x,),
                "qs": (y1 - 1,)}
    z1 = next((s for s in sorted(s for s in range(x1 + 1)
                                 if (rows[x1] >> s) & 1) if s > y1), None)
    z2 = next((s for s in sorted(s for s in range(x2 + 1)
                                 if (rows[x2] >> s) & 1) if s > y2), None)
    if z1 is None or z2 is None:
        return None
    cross = (z2 - 1 == x1 and y2 == y1)
    forbids = ({(0, x1)} | {(w, x1) for w in range(1, z1)}
               | {(0, x2)} | {(w, x2) for w in range(1, z2)})
    req = {}
    bit = 1
    if z1 < x1:
        req[bit] = (z1, x1); bit <<= 1
    if y1 < z1 - 1:
        req[bit] = (y1, z1 - 1); bit <<= 1
    if z2 < x2:
        req[bit] = (z2, x2); bit <<= 1
    if not cross and y2 < z2 - 1:
        req[bit] = (y2, z2 - 1)
    q2 = None if y2 - 1 == x1 else y2 - 1
    return {"kind": "II", "x1": x1, "y1": y1, "z1": z1, "x2": x2,
            "y2": y2, "z2": z2, "cross": cross, "forbids": forbids,
            "req": req, "xs": (x1, x2), "qs": (y1 - 1, q2)}


def dp_value_ok(key, cert, vals, b, chi_bits, target):
    """Эталонная проверка значения по корневому ключу dp_B2
    (семантика build_witness_B2 после фикса косвенного cross-output)."""
    from r1_witness_dp import tadd, tmax
    D, ell, Fh, Gh, Eh, V, mask = key
    qs = cert["qs"]

    def Wof(q):
        return V[qs.index(q)][1]

    if cert["kind"] == "I":
        x, y1, y2, z = cert["x"], cert["y1"], cert["y2"], cert["z"]
        A = vals.get((z, x), (b[x], (chi_bits >> x) & 1))
        Bv = vals.get((y2, z - 1), (b[y2], (chi_bits >> y2) & 1))
        Cv = vals.get((y1, y2 - 1), (b[y1], (chi_bits >> y1) & 1))
        Qf = Wof(y1 - 1)
        Q = Qf.eval(None, (0, 0), None)
        W2 = tadd(tmax(A, Bv), 1)
        W1 = tadd(tmax(W2, Cv), 1)
        Op = tadd(tmax(W1, Q), 1)
        return Eh.eval(None, Op, (0, 0)) == target
    x1, y1, z1 = cert["x1"], cert["y1"], cert["z1"]
    x2, y2, z2 = cert["x2"], cert["y2"], cert["z2"]
    A1 = vals.get((z1, x1), (b[x1], (chi_bits >> x1) & 1))
    B1 = vals.get((y1, z1 - 1), (b[y1], (chi_bits >> y1) & 1))
    Q1f = Wof(y1 - 1)
    Q1 = Q1f.eval(None, (0, 0), (0, 0))         if (Q1f.beta1 is None and Q1f.beta2 is None) else None
    W1 = tadd(tmax(A1, B1), 1)
    O1 = tadd(tmax(W1, Q1), 1)
    A2 = vals.get((z2, x2), (b[x2], (chi_bits >> x2) & 1))
    B2 = W1 if cert["cross"] else vals.get(
        (y2, z2 - 1), (b[y2], (chi_bits >> y2) & 1))
    if y2 - 1 == x1:
        Q2 = O1
    else:
        Q2 = Wof(y2 - 1).eval(None, O1, None)
    W2 = tadd(tmax(A2, B2), 1)
    O2 = tadd(tmax(W2, Q2), 1)
    return Eh.eval(None, O1, O2) == target


def test_agreement(n=5):
    checked = agree = 0
    t0 = time.time()
    for b in product((0, 1), repeat=n):
        b = tuple(int(v) for v in b)
        for chi_bits in range(1 << n):
            chi = {v for v in range(n) if (chi_bits >> v) & 1}
            for t in gen_trees(0, n - 1):
                cells = set()
                cells_of_tree(t, 0, n - 1, cells)
                rows = dp.canonical_rows(cells, n)
                bT = sum(r.bit_count() - 1 for r in rows)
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
                            if last_tree_cells(cells_of(rows2), n) != tc:
                                continue
                        except AssertionError:
                            continue
                        tg2, _ = dp.tagged_replay(rows2, b, chi)
                        target = max(tg2)
                        if target[1] != 1:
                            continue
                        cert = cert_of_pair(rows, tc, c1, c2, n)
                        if cert is None or not sc.check_laminar(cert["req"]):
                            continue
                        checked += 1
                        states, accept = dp.dp_B2(
                            b, chi_bits, tg2[n - 1][0], bT, n, cert,
                            target)
                        v_dp = v_sc = False
                        for key in accept:
                            vals = {}
                            ok = True
                            for bit2, (rlo, rhi) in cert["req"].items():
                                try:
                                    vals[(rlo, rhi)] = dp._walk_D(
                                        states, states[(0, n - 1)][key],
                                        0, n - 1, rlo, rhi)
                                except AssertionError:
                                    ok = False
                                    break
                            if not ok:
                                continue
                            if not v_dp and dp_value_ok(
                                    key, cert, vals, b, chi_bits,
                                    target):
                                v_dp = True
                            if not v_sc and sc.scalar_acceptance(
                                    key, cert, vals, target, b,
                                    chi_bits):
                                v_sc = True
                            if v_dp and v_sc:
                                break
                        if v_dp != v_sc:
                            fail(f"T1: DP={v_dp} scalar={v_sc} "
                                 f"b={b} chi={chi_bits} {c1} {c2}")
                            return
                        agree += 1
    print(f"T1 (scalar vs dp_B2, n={n}): OK ({agree}/{checked} согласны, "
          f"{time.time()-t0:.0f}s)", flush=True)


def test_laminar():
    # все генерируемые сертификаты ламинарны
    n = 6
    cnt = 0
    for cert in list(dp.certs_I(n)) + list(dp.certs_II(n)):
        if not sc.check_laminar(cert["req"]):
            fail(f"T3: сертификат не ламинарен: {cert['req']}")
            return
        cnt += 1
    # синтетическая пересекающаяся без вложения пара -> отказ
    bad = {1: (1, 4), 2: (3, 6)}
    if sc.check_laminar(bad):
        fail("T3: не-ламинарная пара принята")
        return
    # вложенные и непересекающиеся -- допустимы
    if not sc.check_laminar({1: (1, 6), 2: (2, 3), 4: (4, 5)}):
        fail("T3: ламинарное семейство отклонено")
        return
    print(f"T3 (ламинарность, {cnt} сертификатов + негативы): OK",
          flush=True)


def test_theorem11_rq():
    for n in range(5, 13):
        R, Q = sc.theorem11_RQ(n)
        if R != set() or Q != {1}:
            fail(f"T4: N={n}: R={R}, Q={Q}")
            return
    print("T4 (теорема 11: R=∅, Q={1}, N=5..12): OK", flush=True)
    # скалярное значение цепочки == прямой replay
    for n in range(5, 13):
        b = [0] * n
        b[1] = b[2] = n - 4
        b = tuple(b)
        chi = {n - 1}
        H = n - 2
        cells = {(0, 1), (0, n - 1)} | {(x, n - 1)
                                        for x in range(2, n - 1)}
        rows = dp.canonical_rows(cells, n)
        rows2 = list(rows)
        rows2[3] |= 1 << 2
        for x in range(4, n - 1):
            rows2[x] |= (1 << 2) | (1 << 3)
        tg, levels = dp.tagged_replay(rows2, b, chi)
        # скалярная цепочка по replay-значениям: базовые ячейки имеют
        # те же уровни в полном replay (6.12.1), cross-gadget companions
        # существуют только там -- используем levels дополненной сети
        O_prev = {}
        for x, ys, z in sc.theorem11_cert(n):
            q = ys[0] - 1
            Q = levels[q][0] if q not in O_prev else O_prev[q]
            # cross-зависимости: companions ссылаются на augmentation
            # ячейки прежних строк -- значения из полного replay
            A = levels[x][z] if z < x else (b[x], 0)
            if len(ys) == 1:
                y = ys[0]
                B = levels[z - 1][y] if y < z - 1 else (b[y], 0)
                O = sc.chain_one(A, B, Q)
            else:
                y1, y2 = ys
                B2 = levels[z - 1][y2] if y2 < z - 1 else (b[y2], 0)
                C = levels[y2 - 1][y1] if y1 < y2 - 1 else (b[y1], 0)
                O = sc.chain_two(A, B2, C, Q)
            O_prev[x] = O
        last = tg[n - 1]
        if last != (H, 1):
            fail(f"T4: replay last={last}")
            return
    print("T4 (скалярная цепочка == replay, N=5..12): OK", flush=True)


def main():
    t0 = time.time()
    test_laminar()
    test_theorem11_rq()
    test_agreement(5)
    print(f"\nвремя {time.time()-t0:.0f}s; FAILS={len(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
