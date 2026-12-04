"""Проверка решётчатой теоремы для D_eq на вещественных профилях.

Утверждения (точная арифметика Fraction):
  (L) всякая zero-defect задержка D (дерево с B + D = f, D = E) лежит в
      решётке D_k = U - k, k = 0..N-1,  U = e_min(b) + N - 1;
  (P) положительные k образуют префикс {0..k_max} без пропусков
      (монотонность => бинарный поиск по k законен);
  (E) U - k_max == d_eq(b) независимым спектральным методом;
  (R) recognition старым r=0 DP (build_witness_k, k=0) на каждой точке
      решётки согласован с перечислением деревьев (ширины <= 5).

Профили: случайные Fraction-компоненты (знаменатели 1..4), плюс
структурированные (ступеньки, константы, смешанные).

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_deq_lattice.py
"""
from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

ROOT = Path("/home/work/DSE/fronts")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments/eval"))

import dr_core as dr
import fronts.thresholds as th
from dr_locked_shared_scan import trees_of
from r1_witness_dp import build_witness_k

OUT = ROOT / "experiments/eval/intermediate_pilot"


def zero_defect_delays(b):
    """Множество D zero-defect деревьев (Fraction) перечислением."""
    n = len(b)
    trees = trees_of(n)
    emin = max([b[0]] + [b[v] - v + 1 for v in range(1, n)])
    f = 2 * n - 2 + emin
    S = set()
    for rec in trees:
        o = dr.eval_int(rec.rows, b)[1]     # работает и с Fraction
        D = max(o)
        if rec.B + D == f:
            S.add(D)
    return S, emin, f


def check_profile(args):
    b, do_dp = args
    b = tuple(Fraction(x) for x in b)
    n = len(b)
    S, emin, f = zero_defect_delays(b)
    U = emin + n - 1
    stats = Counter()
    bad = []
    # (L) решётка
    ks = set()
    for D in S:
        k = U - D
        if k.denominator != 1 or not (0 <= k <= n - 1):
            stats["L_viol"] += 1
            bad.append({"b": [str(x) for x in b], "D": str(D),
                        "U": str(U), "why": "off-lattice"})
        else:
            ks.add(int(k))
    # (P) префикс
    if ks and ks != set(range(0, max(ks) + 1)):
        stats["P_viol"] += 1
        bad.append({"b": [str(x) for x in b], "ks": sorted(ks),
                    "why": "gap"})
    if 0 not in ks:
        stats["ripple_missing"] += 1
        bad.append({"b": [str(x) for x in b], "why": "U not zero-defect"})
    # (E) совпадение с независимым d_eq
    deq = th.d_eq(b)
    k_max = max(ks) if ks else None
    if k_max is not None and deq != U - k_max:
        stats["E_viol"] += 1
        bad.append({"b": [str(x) for x in b], "d_eq": str(deq),
                    "U_minus_kmax": str(U - k_max), "why": "d_eq"})
    # (R) recognition r=0 DP на решётке
    if do_dp:
        chi = (1 << n) - 1
        for k in range(n):
            H = U - k
            w = build_witness_k(b, chi, H, 0, 0, 0)
            has = H in S
            stats["dp_checks"] += 1
            if (w is not None) != has:
                stats["R_viol"] += 1
                bad.append({"b": [str(x) for x in b], "k": k,
                            "H": str(H), "dp": w is not None,
                            "enum": has, "why": "recognition"})
            elif w is not None:
                rows = tuple(w["rows"]) if isinstance(w, dict) \
                    else tuple(w)
                o = dr.eval_int(rows, b)[1]
                if not (sum(r.bit_count() - 1 for r in rows)
                        == f - H and max(o) == H and o[-1] == H):
                    stats["R_witness_bad"] += 1
                    bad.append({"b": [str(x) for x in b], "k": k,
                                "why": "witness replay"})
    return stats, bad


def random_profile(rng, n):
    return tuple(Fraction(rng.randint(0, 8), rng.choice((1, 1, 2, 3, 4)))
                 for _ in range(n))


def main():
    rng = random.Random(77)
    tasks = []
    for n in range(2, 8):
        for _ in range(300):
            tasks.append((random_profile(rng, n), n <= 5))
        # структурированные
        tasks.append((tuple(Fraction(1, 2) for _ in range(n)), n <= 5))
        tasks.append((tuple(Fraction(3, 2) for _ in range(n)), n <= 5))
        tasks.append((tuple(Fraction(i, 2) for i in range(n)), n <= 5))
        tasks.append((tuple(Fraction(0) if i % 2 else Fraction(5, 3)
                            for i in range(n)), n <= 5))
        tasks.append((tuple(Fraction(7, 3) if i >= n - 2 else Fraction(0)
                            for i in range(n)), n <= 5))
    t0 = time.time()
    tot = Counter()
    bads = []
    with Pool(12) as pool:
        for stats, bad in pool.imap_unordered(check_profile, tasks,
                                              chunksize=4):
            tot.update(stats)
            bads.extend(bad)
    print(f"profiles={len(tasks)} ({time.time() - t0:.0f}s)")
    print(dict(tot))
    print("violations:", len(bads))
    for r in bads[:10]:
        print(r)
    summary = {"profiles": len(tasks), "stats": dict(tot),
               "violations": bads[:100],
               "elapsed_s": round(time.time() - t0, 1)}
    (OUT / "dr_deq_lattice_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()