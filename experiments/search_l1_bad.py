"""Поиск (L1-bad) оптимальных сетей при r=1 (обновление 2026-11-29, §6.1).

(L1-bad): оптимальная exact-сеть M (размер C+1, задержка ровно D) с
  o_{N-1}(M, b) = (H, 0)   -- последний выход уровня H, но без tagged-пути,
  D(M, b)      = (H, 1)   -- tagged-критический путь на более раннем выходе.

Полнота класса: по §6.1 каждая оптимальная сеть при r=1 равна M_T + X,
|X| <= 1, B_T in {C, C+1}. Поэтому перебор всех деревьев T с D_T(b) = H
плюс одна ячейка для B_T = C покрывает ВСЕ оптимальные сети:
  - найденный (L1-bad) -- настоящий контрпример к (L1);
  - отсутствие (L1-bad) при наличии (L1-good) -- подтверждение (L1)
    для данной точки в полном классе.

Exactness на b: лексикографический max выходов == (H, 1)
(задержка ровно D на исходном профиле a -- сверяется replay для находок).
"""
import json
import math
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

from fronts.constructors.intermediate_q import (
    _gen_shapes, _level, _cells, _canonical_rows,
)
from fronts.cellmap.model import evaluate_rows, check_validity, network_delay
from fronts.thresholds import snir_f
from verify_r1_structure import tagged_outputs, collect_r1_points, shapes

ROOT = Path(__file__).resolve().parent.parent


def lexmax(tagged):
    return max(tagged)


def scan_point(a, D):
    """Полный перебор оптимальных сетей точки (a, D) с r=1."""
    n = len(a)
    H = math.floor(D)
    b = tuple((av - D).__ceil__() + H for av in a)
    chi = {v for v in range(n) if (D - a[v]).denominator == 1}
    C = math.ceil(snir_f(a) - D)
    lc, cc = {}, {}
    stat = Counter()
    bad_examples = []
    for sh in shapes(n):
        if _level(sh, b, 0, n - 1, lc) != H:
            continue
        cells = _cells(sh, 0, n - 1, cc)
        rows = _canonical_rows(cells, n)
        cost, _, _ = evaluate_rows(rows, b)
        if cost == C + 1:
            cand = [("canon", rows)]
        elif cost == C:
            cand = []
            for x in range(1, n):
                for y in range(x):
                    if (rows[x] >> y) & 1:
                        continue
                    rows2 = list(rows)
                    rows2[x] |= 1 << y
                    ok, _ = check_validity(rows2, n)
                    if not ok:
                        continue
                    c2, _, _ = evaluate_rows(rows2, b)
                    if c2 == C + 1:
                        cand.append(("repair", rows2))
        else:
            continue
        for kind, rw in cand:
            tout = tagged_outputs(rw, b, chi)
            if lexmax(tout) != (H, 1):
                stat[f"{kind}_not_exact"] += 1
                continue
            stat[f"{kind}_optimal"] += 1
            if tout[-1] == (H, 1):
                stat[f"{kind}_good"] += 1
            elif tout[-1][0] == H and tout[-1][1] == 0:
                stat[f"{kind}_BAD"] += 1
                bad_examples.append((kind, rw))
            else:
                stat[f"{kind}_gap"] += 1   # последний выход ниже H
    return C, H, stat, bad_examples


def main():
    t0 = time.time()
    pts = collect_r1_points()
    print(f"r=1 точек: {len(pts)} (полный класс оптимальных сетей)")
    total = Counter()
    n_bad_pts = n_good_pts = n_no_opt = 0
    for a, D, size, label in pts:
        C, H, stat, bad = scan_point(a, D)
        total.update(stat)
        n_opt = sum(v for k, v in stat.items() if k.endswith("_optimal"))
        n_good = sum(v for k, v in stat.items() if k.endswith("_good"))
        n_bad = sum(v for k, v in stat.items() if k.endswith("_BAD"))
        if n_opt == 0:
            n_no_opt += 1
            print(f"  !! {label} D={D}: оптимальных сетей не найдено "
                  f"(класс неполон?)", flush=True)
        if n_good:
            n_good_pts += 1
        if n_bad:
            n_bad_pts += 1
            for kind, rw in bad[:2]:
                d_a = network_delay(rw, a)
                print(f"  (L1-bad) {label} D={D} a={tuple(str(x) for x in a)} "
                      f"kind={kind} rows={[hex(r) for r in rw]} "
                      f"replay_a={d_a}", flush=True)
    print(f"\nточек с (L1-good) сетью: {n_good_pts}/{len(pts)}")
    print(f"точек с (L1-bad) сетью:  {n_bad_pts}/{len(pts)}")
    print(f"точек без оптимальных сетей в классе: {n_no_opt}")
    print(f"сети: {dict(total)}")
    print(f"время: {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
