"""Быстрая версия q-гипотезы: однопроходное бакетирование деревьев по уровню.

Оригинал (constructors/intermediate_q.py) для каждого кандидата D
перебирает все Catalan-many деревья. Здесь: один проход — уровень каждого
дерева вычисляется один раз (мемоизация по поддеревьям), деревья
раскладываются по бакетам уровня; кандидат смотрит только свой бакет.

Эквивалентность медленной версии проверяется на n=10/12, затем считаются
db-профили n=14 и (если хватит памяти/времени) n=16.
"""
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

from fronts.cellmap.model import ceil_fraction, evaluate_rows
from fronts.classify import classify
from fronts.constructors.intermediate_q import (
    _cells, _gen_shapes, _level, _canonical_rows,
)

ROOT = Path(__file__).resolve().parent.parent


def q_points_fast(a, *, max_n=16):
    p = tuple(Fraction(x) for x in a)
    n = len(p)
    if n > max_n:
        raise ValueError(f"n={n} > max_n={max_n}")
    zm = classify(p)
    lattice = zm.equality_lattice

    candidates = set()
    for d_lo, d_hi in zip(lattice, lattice[1:]):
        for v in range(n):
            for k in range(n):
                d = p[v] + k
                if d_lo < d < d_hi:
                    candidates.add(d)
    if not candidates:
        return {}

    shapes = _gen_shapes(0, n - 1)
    lvl_cache: dict = {}
    cells_cache: dict = {}
    by_level: dict = {}
    cand = set(candidates)
    for shape in shapes:
        lvl = _level(shape, p, 0, n - 1, lvl_cache)
        if lvl in cand:
            by_level.setdefault(lvl, []).append(shape)

    out = {}
    for D in sorted(candidates):
        best = None
        for shape in by_level.get(D, ()):
            cells = _cells(shape, 0, n - 1, cells_cache)
            rowsT = _canonical_rows(cells, n)
            cost, outputs, _ = evaluate_rows(rowsT, p)
            K = ceil_fraction(max(outputs) - D)
            val = cost + K
            if best is None or val < best:
                best = val
        if best is not None:
            out[D] = best
    return out


def slow_q(a):
    from fronts.constructors.intermediate_q import intermediate_q_points
    return {p.D: p.size for p in intermediate_q_points(a, max_n=14)}


def main():
    # 1) эквивалентность на n=10 (5 профилей из экспериментов) и n=12 (db)
    print("== эквивалентность fast vs slow ==", flush=True)
    exp = json.loads((ROOT / "experiments" /
                      "intermediate_exp_results.json").read_text())
    sample = [r for r in exp if r.get("series") == "A" and "error" not in r][:5]
    for r in sample:
        a = tuple(Fraction(x) for x in r["profile"])
        t = time.time(); qf = q_points_fast(a); tf = time.time() - t
        t = time.time(); qs = slow_q(a); ts = time.time() - t
        print(f"  n=10 {r['tag']}: fast={tf:.2f}s slow={ts:.2f}s "
              f"match={qf == qs}", flush=True)
    for f in sorted((ROOT / "db" / "exact").glob("n12/*.json")):
        rec = json.loads(f.read_text())
        if not rec["complete"]:
            continue
        a = tuple(Fraction(x) for x in rec["profile"])
        t = time.time(); qf = q_points_fast(a); tf = time.time() - t
        t = time.time(); qs = slow_q(a); ts = time.time() - t
        print(f"  n=12 {f.stem[:8]}: fast={tf:.2f}s slow={ts:.2f}s "
              f"match={qf == qs}", flush=True)

    # 2) n=14 против сертифицированной базы
    print("== n=14: fast vs сертифицированная база ==", flush=True)
    import fronts
    for f in sorted((ROOT / "db" / "exact").glob("n14/*.json")):
        rec = json.loads(f.read_text())
        if not rec["complete"]:
            continue
        a = tuple(Fraction(x) for x in rec["profile"])
        th = fronts.thresholds
        d_eq, d_rip = th.d_eq(a), th.d_ripple(a)
        cert = {Fraction(p["D"]): p["size"] for p in rec["points"]
                if d_eq < Fraction(p["D"]) <= d_rip
                and (Fraction(p["D"]) - d_eq).denominator != 1}
        t = time.time()
        q = q_points_fast(a)
        dt = time.time() - t
        miss = {D for D in cert if D not in q}
        extra = {D for D in q if D not in cert}
        mism = {D: (cert[D], q[D]) for D in cert.keys() & q.keys()
                if cert[D] != q[D]}
        print(f"  {f.stem[:8]}: cert={len(cert)} q={len(q)} "
              f"miss={len(miss)} extra={len(extra)} mism={len(mism)} "
              f"({dt:.0f}s)", flush=True)
        if mism:
            print("   ", mism, flush=True)

    # 3) n=16: один профиль, если есть промежуточные, против базы
    print("== n=16: проба ==", flush=True)
    for f in sorted((ROOT / "db" / "exact").glob("n16/*.json"))[:40]:
        rec = json.loads(f.read_text())
        if not rec["complete"]:
            continue
        a = tuple(Fraction(x) for x in rec["profile"])
        th = fronts.thresholds
        d_eq, d_rip = th.d_eq(a), th.d_ripple(a)
        cert = {Fraction(p["D"]): p["size"] for p in rec["points"]
                if d_eq < Fraction(p["D"]) <= d_rip
                and (Fraction(p["D"]) - d_eq).denominator != 1}
        if not cert:
            continue
        t = time.time()
        try:
            q = q_points_fast(a)
        except MemoryError:
            print(f"  {f.stem[:8]}: MemoryError", flush=True)
            break
        dt = time.time() - t
        miss = {D for D in cert if D not in q}
        extra = {D for D in q if D not in cert}
        mism = {D: (cert[D], q[D]) for D in cert.keys() & q.keys()
                if cert[D] != q[D]}
        print(f"  {f.stem[:8]}: cert={len(cert)} q={len(q)} "
              f"miss={len(miss)} extra={len(extra)} mism={len(mism)} "
              f"({dt:.0f}s)", flush=True)
        if mism:
            print("   ", mism, flush=True)
        break  # один профиль для пробы


if __name__ == "__main__":
    sys.exit(main())
