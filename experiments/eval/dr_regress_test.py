"""Регрессии dr_core на явных примерах документа (обновление (9)).

Источники (номера разделов — «Промежуточные_точки_r0_r1_обновление(9).md»):

- eval_int сверен с fronts.cellmap.model.evaluate_rows (Fraction replay);
- 6.38: b=(0,2,0,0,0,0), H=4: T_bad gamma=2>K=1, T_good gamma=1=K,
  q_{{4}}=9=s_{{4}}^=, нижний endpoint R с B_R=8=C, D_R=E_R=4 (зона);
- 6.41: b=(15,9,3,8,11,12), H=16, v=4: q=11, ровно три минимизатора
  (B,K,S)=(9,2,5),(9,2,4),(9,2,3), gamma=3,3,2; X(T3)={(2,1),(3,1)};
  s_{{4}}^=(16)=11; зона (s_b^= = 9 = C);
- 6.42: b=(5,2,4,2,2,2), H=7, v=3: единственный минимизатор, q=10,
  gamma=1=K при S=2 (упреждающий collapse), X={(2,1)};
- 6.45: b=(3,0,0,0,0,0), H=4, T=(0,(1,((2,3),(4,5)))): gamma=3,
  X={(2,1),(3,1),(4,1)} (shared companion);
- 6.46: b=(0,0,1,0,0), H=4, v=3: q_{{3}}=7, единственное дерево
  d=(1,2,3,4,4), K=0;
- 6.50: b=(1,1,1,1,3,6), H=9, chi={5}: C=3, s_b^=(9)=7, Delta=4,
  q_{{5}}=7=s_{{5}}^=(9); (DR) с (Delta-1)_+=3 выполнена;
- 6.35/теорема 11 (растущая серия) N=5,6,7: b=(0,N-4,N-4,0,...,0),
  chi={N-1}, H=N-2: q=3N-8, s_b,chi^= =4N-13, Delta=N-4, min(gamma-K)
  по минимизаторам равен N-5=Delta-1 (насыщение (DB)/(DR));
- 6.52: b=(1,0,0): s(2)=3, s(3)=2.

Run: .venv/bin/python -u experiments/eval/dr_regress_test.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from fronts.cellmap import all_networks
from fronts.cellmap.model import evaluate_rows

import dr_core as dr

FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("FAIL:", msg, flush=True)


def tree_by_depths(wd, depths):
    hits = [tr for tr in wd.trees if tr[1] == tuple(depths)]
    assert len(hits) <= 1, f"depths {depths} not unique: {len(hits)}"
    return hits[0] if hits else None


def test_eval_int():
    import random
    rng = random.Random(20261202)
    for n, trials in ((5, 8), (6, 4)):
        nets = all_networks(n)
        for _ in range(trials):
            a = [rng.randint(0, 9) for _ in range(n)]
            for rows in rng.sample(nets, min(60, len(nets))):
                c1, o1, _ = evaluate_rows(rows, a)
                c2, o2 = dr.eval_int(rows, a)
                check(c1 == c2 and tuple(o1) == o2,
                      f"eval_int mismatch n={n} rows={rows} a={a}: "
                      f"{c1},{o1} vs {c2},{o2}")
    print("eval_int vs evaluate_rows: OK", flush=True)


def test_638():
    o = dr.ProfileOracle((0, 2, 0, 0, 0, 0))
    H = 4
    check(o.Delta(H) == 0, f"6.38: Delta={o.Delta(H)} != 0 (зона)")
    res = o.check(H, 4)
    check(res.q == 9, f"6.38: q_{{4}}={res.q} != 9")
    got = {m.depths: (m.B, m.K, m.S, m.gamma) for m in res.minimizers}
    want = {
        (2, 2, 2, 4, 4, 3): (8, 1, 2, 2),   # T_bad
        (2, 2, 3, 4, 4, 2): (8, 1, 1, 1),   # T_good
    }
    check(got == want, f"6.38: minimizers {got} != {want}")
    tgood = [m for m in res.minimizers if m.S == 1]
    check(len(tgood) == 1 and tgood[0].repairs
          and ((3, 2),) in tgood[0].repairs,
          f"6.38: T_good repair {tgood and tgood[0].repairs} != ((3,2),)")
    tbad = [m for m in res.minimizers if m.S == 2]
    check(len(tbad) == 1 and tbad[0].repairs
          and ((3, 2), (4, 2)) in tbad[0].repairs,
          f"6.38: T_bad repair {tbad and tbad[0].repairs}")
    check(not res.minrep_violation and not res.dr_violation,
          "6.38: неожиданное нарушение")
    check(o.s_tagged(4, (4,)) == 9, f"6.38: s_{{4}}^= {o.s_tagged(4, (4,))}")
    print("6.38 (T_bad/T_good, q=9): OK", flush=True)


def test_641():
    o = dr.ProfileOracle((15, 9, 3, 8, 11, 12))
    H = 16
    check(o.Delta(H) == 0, f"6.41: Delta={o.Delta(H)} != 0")
    res = o.check(H, 4)
    check(res.q == 11, f"6.41: q={res.q} != 11")
    got = {m.depths: (m.B, m.K, m.S, m.gamma) for m in res.minimizers}
    want = {
        (1, 2, 3, 5, 5, 4): (9, 2, 5, 3),   # T1
        (1, 2, 4, 5, 5, 3): (9, 2, 4, 3),   # T2
        (1, 3, 4, 5, 5, 2): (9, 2, 3, 2),   # T3
    }
    check(got == want, f"6.41: minimizers {got} != {want}")
    t3 = [m for m in res.minimizers if m.S == 3]
    check(len(t3) == 1 and ((2, 1), (3, 1)) in t3[0].repairs,
          f"6.41: T3 repair {t3 and t3[0].repairs}")
    check(o.s_tagged(16, (4,)) == 11, "6.41: s_{{4}}^= != 11")
    check(not res.minrep_violation and not res.minsrep_violation
          and not res.dr_violation, "6.41: неожиданное нарушение")
    print("6.41 (три минимизатора, gamma=3/3/2): OK", flush=True)


def test_642():
    o = dr.ProfileOracle((5, 2, 4, 2, 2, 2))
    res = o.check(7, 3)
    check(res.q == 10, f"6.42: q={res.q} != 10")
    check(len(res.minimizers) == 1, f"6.42: minimizers={len(res.minimizers)}")
    m = res.minimizers[0]
    check(m.depths == (1, 2, 3, 5, 5, 4) and (m.B, m.K, m.S, m.gamma)
          == (9, 1, 2, 1),
          f"6.42: {(m.depths, m.B, m.K, m.S, m.gamma)}")
    check(((2, 1),) in m.repairs, f"6.42: repairs {m.repairs}")
    print("6.42 (упреждающий collapse, gamma=1): OK", flush=True)


def test_645():
    o = dr.ProfileOracle((3, 0, 0, 0, 0, 0))
    wd = o.wd
    tr = tree_by_depths(wd, (1, 2, 4, 4, 4, 4))
    check(tr is not None, "6.45: дерево не найдено")
    t, depths, rows, cmask, B, proper = tr
    check(dr.eval_int(rows, o.b)[1] == (3, 4, 5, 5, 6, 4),
          f"6.45: outputs {dr.eval_int(rows, o.b)[1]}")
    g, repairs = o.gamma_and_repairs(cmask, 4, proper)
    check(g == 3, f"6.45: gamma={g} != 3")
    check(((2, 1), (3, 1), (4, 1)) in repairs,
          f"6.45: repairs {repairs}")
    print("6.45 (shared companion, gamma=3): OK", flush=True)


def test_646():
    o = dr.ProfileOracle((0, 0, 1, 0, 0))
    res = o.check(4, 3)
    check(res.q == 7, f"6.46: q={res.q} != 7")
    check(len(res.minimizers) == 1
          and res.minimizers[0].depths == (1, 2, 3, 4, 4)
          and res.minimizers[0].K == 0,
          f"6.46: {[(m.depths, m.K) for m in res.minimizers]}")
    print("6.46 (q_{{3}}=7, единственное дерево): OK", flush=True)


def test_650():
    o = dr.ProfileOracle((1, 1, 1, 1, 3, 6))
    H = 9
    C = dr.arrival_snir_C(o.b, H)
    check(C == 3, f"6.50: C={C} != 3")
    check(o.s_exact(H) == 7, f"6.50: s_b^=(9)={o.s_exact(H)} != 7")
    check(o.Delta(H) == 4, f"6.50: Delta={o.Delta(H)} != 4")
    res = o.check(H, 5)
    check(res.q == 7, f"6.50: q_{{5}}={res.q} != 7")
    check(o.s_tagged(H, (5,)) == 7, f"6.50: s_{{5}}^={o.s_tagged(H, (5,))}")
    check(not res.dr_violation, "6.50: ложное нарушение (DR)")
    print("6.50 (Delta=4, q=s=7, (DB) не равенство): OK", flush=True)


def test_series():
    for n in (5, 6, 7):
        h = n - 4
        b = tuple([0, h, h] + [0] * (n - 3))
        H = n - 2
        o = dr.ProfileOracle(b)
        res = o.check(H, n - 1)
        check(res.q == 3 * n - 8, f"серия N={n}: q={res.q} != {3*n-8}")
        check(o.Delta(H) == n - 4,
              f"серия N={n}: Delta={o.Delta(H)} != {n-4}")
        check(o.s_tagged(H, (n - 1,)) == 4 * n - 13,
              f"серия N={n}: s^=={o.s_tagged(H, (n-1,))} != {4*n-13}")
        gmin = min(m.gamma - m.K for m in res.minimizers
                   if m.gamma is not None)
        check(gmin == n - 5,
              f"серия N={n}: min(gamma-K)={gmin} != {n-5}")
        check(not res.dr_violation,
              f"серия N={n}: ложное нарушение (DR)")
        print(f"серия N={n} (q={3*n-8}, s=4n-13, gamma-K={n-5}): OK",
              flush=True)


def test_652():
    o = dr.ProfileOracle((1, 0, 0))
    check(o.s_exact(2) == 3, f"6.52: s(2)={o.s_exact(2)} != 3")
    check(o.s_exact(3) == 2, f"6.52: s(3)={o.s_exact(3)} != 2")
    print("6.52 (два бюджета несводимы): OK", flush=True)


def main():
    t0 = time.time()
    test_eval_int()
    test_652()
    test_646()
    test_638()
    test_645()
    test_642()
    test_641()
    test_650()
    test_series()
    print(f"\nвремя {time.time()-t0:.0f}s; FAILS={len(FAILS)}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
