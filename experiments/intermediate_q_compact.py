"""q-гипотеза для n=16: компактное DAG-представление деревьев.

Вместо вложенных кортежей (9.7M объектов для n=16 -> OOM под 8GB):
каждая форма дерева — три массива int (split, left_id, right_id),
поддеревья интернированы (хранятся один раз на интервал). Уровень
считается при создании id за O(1). Деревья с уровнем вне кандидатов
не материализуются в cells/evaluate_rows.
"""
import json
import sys
import time
from array import array
from fractions import Fraction
from pathlib import Path

from fronts.cellmap.model import ceil_fraction, evaluate_rows, tree_to_rows
from fronts.classify import classify

ROOT = Path(__file__).resolve().parent.parent


def q_points_compact(a, *, verbose=False):
    p = tuple(Fraction(x) for x in a)
    n = len(p)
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
    cand = set(candidates)
    cap = max(candidates)  # уровень ребёнка <= cap-1 < cap; корень == D

    # DAG: id -> (split k, left id, right id); листья id 0..n-1 (k=-1)
    split = array("i", [-1] * n)
    left = array("i", [-1] * n)
    right = array("i", [-1] * n)
    level = [p[i] for i in range(n)]
    # shapes[lo][hi] -> список id форм на листьях lo..hi
    shapes = [[None] * n for _ in range(n)]
    for i in range(n):
        shapes[i][i] = [i]

    for length in range(2, n + 1):
        for lo in range(0, n - length + 1):
            hi = lo + length - 1
            ids = []
            for k in range(lo + 1, hi + 1):
                for li in shapes[lo][k - 1]:
                    ll = level[li]
                    if ll >= cap:      # ребёнок с уровнем >= cap не даст корня <= cap
                        continue
                    for ri in shapes[k][hi]:
                        rl = level[ri]
                        if rl >= cap:
                            continue
                        lvl = 1 + (ll if ll > rl else rl)
                        split.append(k)
                        left.append(li)
                        right.append(ri)
                        level.append(lvl)
                        ids.append(len(split) - 1)
            shapes[lo][hi] = ids
    if verbose:
        print(f"    DAG: {len(split)} узлов", flush=True)

    # бакеты по уровню только для кандидатов
    buckets = {D: [] for D in cand}
    for sid in shapes[0][n - 1]:
        lv = level[sid]
        if lv in buckets:
            buckets[lv].append(sid)

    def cells_of(sid, memo):
        if sid in memo:
            return memo[sid]
        if split[sid] == -1:
            res = frozenset()
        else:
            k = split[sid]
            res = (cells_of(left[sid], memo) | cells_of(right[sid], memo)
                   | frozenset({(_lo_of(sid), _hi_of(sid))}))
        memo[sid] = res
        return res

    # границы интервала узла: восстановим по дереву листьев
    def _lo_of(sid):
        while split[sid] != -1:
            sid = left[sid]
        return sid

    def _hi_of(sid):
        while split[sid] != -1:
            sid = right[sid]
        return sid

    out = {}
    memo: dict = {}
    for D in sorted(candidates):
        best = None
        for sid in buckets[D]:
            cells = cells_of(sid, memo)
            per_row = [set() for _ in range(n)]
            for u, v in cells:
                per_row[v].add((u, v))
            rowsT = tree_to_rows(n, per_row)
            cost, outputs, _ = evaluate_rows(rowsT, p)
            K = ceil_fraction(max(outputs) - D)
            val = cost + K
            if best is None or val < best:
                best = val
        if best is not None:
            out[D] = best
    return out


def main():
    import fronts
    # эквивалентность на n=12/14
    print("== эквивалентность compact vs база (n=12, n=14) ==", flush=True)
    for nn in ("n12", "n14"):
        for f in sorted((ROOT / "db" / "exact").glob(f"{nn}/*.json")):
            rec = json.loads(f.read_text())
            if not rec["complete"]:
                continue
            a = tuple(Fraction(x) for x in rec["profile"])
            th = fronts.thresholds
            d_eq, d_rip = th.d_eq(a), th.d_ripple(a)
            cert = {Fraction(pp["D"]): pp["size"] for pp in rec["points"]
                    if d_eq < Fraction(pp["D"]) <= d_rip
                    and (Fraction(pp["D"]) - d_eq).denominator != 1}
            if not cert:
                continue
            t = time.time()
            q = q_points_compact(a)
            dt = time.time() - t
            mism = {D: (cert[D], q.get(D)) for D in cert if q.get(D) != cert[D]}
            extra = {D for D in q if D not in cert}
            print(f"  {nn} {f.stem[:8]}: cert={len(cert)} q={len(q)} "
                  f"mism={len(mism)} extra={len(extra)} ({dt:.0f}s)", flush=True)
            if mism:
                print("   ", mism, flush=True)

    # прога n=16: первые профили с промежуточными точками
    print("== n=16 против базы ==", flush=True)
    done = 0
    for f in sorted((ROOT / "db" / "exact").glob("n16/*.json")):
        rec = json.loads(f.read_text())
        if not rec["complete"]:
            continue
        a = tuple(Fraction(x) for x in rec["profile"])
        th = fronts.thresholds
        d_eq, d_rip = th.d_eq(a), th.d_ripple(a)
        cert = {Fraction(pp["D"]): pp["size"] for pp in rec["points"]
                if d_eq < Fraction(pp["D"]) <= d_rip
                and (Fraction(pp["D"]) - d_eq).denominator != 1}
        if not cert:
            continue
        t = time.time()
        q = q_points_compact(a, verbose=True)
        dt = time.time() - t
        mism = {D: (cert[D], q.get(D)) for D in cert if q.get(D) != cert[D]}
        extra = {D for D in q if D not in cert}
        print(f"  n16 {f.stem[:8]}: cert={len(cert)} q={len(q)} "
              f"mism={len(mism)} extra={len(extra)} ({dt:.0f}s)", flush=True)
        if mism:
            print("   ", mism, flush=True)
        done += 1
        if done >= 6:
            break


if __name__ == "__main__":
    sys.exit(main())
