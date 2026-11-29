"""q для n=16, заход 2: целочисленные уровни + потоковые бакеты.

Отличия от intermediate_q_compact.py:
- все времена масштабируются на НОК знаменателей -> уровни в array('i'),
  без объектов Fraction (экономия ~1GB на 18M узлов);
- список id полного интервала НЕ хранится: корневые деревья сразу
  раскладываются по бакетам кандидатов;
- сначала печатаются размеры бакетов (объём работы), затем оценка.
"""
import json
import math
import sys
import time
from array import array
from fractions import Fraction
from pathlib import Path

from fronts.cellmap.model import evaluate_rows, tree_to_rows
from fronts.classify import classify

ROOT = Path(__file__).resolve().parent.parent
MAX_EVALS = 3_000_000


def q_points_int(a, *, verbose=True):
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
        return {}, 0
    L = 1
    for x in p:
        L = L * x.denominator // math.gcd(L, x.denominator)
    pi = [int(x * L) for x in p]
    cand_i = {int(D * L): D for D in candidates}
    cap = max(cand_i)

    split = array("i", [-1] * n)
    left = array("i", [-1] * n)
    right = array("i", [-1] * n)
    level = array("i", pi)
    shapes = [[None] * n for _ in range(n)]
    for i in range(n):
        shapes[i][i] = [i]
    buckets = {c: [] for c in cand_i}

    for length in range(2, n + 1):
        top = length == n
        for lo in range(0, n - length + 1):
            hi = lo + length - 1
            ids = [] if not top else None
            for k in range(lo + 1, hi + 1):
                for li in shapes[lo][k - 1]:
                    ll = level[li]
                    if ll >= cap:
                        continue
                    for ri in shapes[k][hi]:
                        rl = level[ri]
                        if rl >= cap:
                            continue
                        lvl = L + (ll if ll > rl else rl)
                        split.append(k)
                        left.append(li)
                        right.append(ri)
                        level.append(lvl)
                        sid = len(split) - 1
                        if top:
                            if lvl in buckets:
                                buckets[lvl].append(sid)
                        else:
                            ids.append(sid)
            if not top:
                shapes[lo][hi] = ids
    total_match = sum(len(b) for b in buckets.values())
    if verbose:
        print(f"    DAG: {len(split)} узлов, совпадающих деревьев: "
              f"{total_match}, бакеты: "
              f"{ {str(cand_i[c]): len(b) for c, b in sorted(buckets.items()) if b} }",
              flush=True)
    if total_match > MAX_EVALS:
        print(f"    пропуск: {total_match} > MAX_EVALS", flush=True)
        return None, total_match

    def _lo_of(sid):
        while split[sid] != -1:
            sid = left[sid]
        return sid

    def _hi_of(sid):
        while split[sid] != -1:
            sid = right[sid]
        return sid

    memo: dict = {}

    def cells_of(sid):
        if sid in memo:
            return memo[sid]
        if split[sid] == -1:
            res = frozenset()
        else:
            res = (cells_of(left[sid]) | cells_of(right[sid])
                   | frozenset({(_lo_of(sid), _hi_of(sid))}))
        memo[sid] = res
        return res

    out = {}
    for ci in sorted(buckets):
        D = cand_i[ci]
        best = None
        for sid in buckets[ci]:
            cells = cells_of(sid)
            per_row = [set() for _ in range(n)]
            for u, v in cells:
                per_row[v].add((u, v))
            rowsT = tree_to_rows(n, per_row)
            cost, outputs, _ = evaluate_rows(rowsT, p)
            eT = max(outputs) - D
            K = -((-eT.numerator) // eT.denominator)  # ceil(eT - D)
            val = cost + K
            if best is None or val < best:
                best = val
        if best is not None:
            out[D] = best
    return out, total_match


def main():
    import fronts
    # самопроверка на n=14 (известное совпадение)
    f14 = ROOT / "db" / "exact" / "n14" / "6bd37d106ed7df3e.json"
    rec = json.loads(f14.read_text())
    a = tuple(Fraction(x) for x in rec["profile"])
    th = fronts.thresholds
    d_eq, d_rip = th.d_eq(a), th.d_ripple(a)
    cert = {Fraction(pp["D"]): pp["size"] for pp in rec["points"]
            if d_eq < Fraction(pp["D"]) <= d_rip
            and (Fraction(pp["D"]) - d_eq).denominator != 1}
    q, _ = q_points_int(a, verbose=False)
    assert q == cert, f"self-check n14 FAILED: {q} vs {cert}"
    print("self-check n14: OK", flush=True)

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
        print(f"  n16 {f.stem[:8]}: cert={len(cert)}", flush=True)
        t = time.time()
        q, nm = q_points_int(a)
        dt = time.time() - t
        if q is None:
            continue
        mism = {D: (cert[D], q.get(D)) for D in cert if q.get(D) != cert[D]}
        extra = {D for D in q if D not in cert}
        print(f"    -> q={len(q)} mism={len(mism)} extra={len(extra)} "
              f"({dt:.0f}s)", flush=True)
        if mism:
            print("    ", mism, flush=True)
        done += 1
        if done >= 5:
            break


if __name__ == "__main__":
    sys.exit(main())
