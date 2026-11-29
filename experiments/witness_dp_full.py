"""Сертифицированное полное интервальное DP для распознавания r=0.

Теорема (см. docs/report_intermediate_points.md §8a):
    r=0  <=>  существует дерево T:  D_T(a) = D,  d_T(0) = h* = 2N-2-C,
    где C = ceil(f(a) - D).

DP хранит только МНОЖЕСТВА состояний P(l,r) ⊆ {(level, left_depth)}
(без разложений и без капов): база P(i,i) = {(a_i, 0)}, переход
    (1+max(l1,l2), 1+h1) для (l1,h1) в P(l,k), (l2,h2) в P(k+1,r).
Уровни выше D отсекаются (все уровни лежат в L = {a_v + k}, |L| <= N^2,
поэтому состояний O(N^3 |L|) независимо от размаха приходов).

Восстановление: обратный DFS по множествам (split k; либо левый уровень
= D-1 и правый <= D-1, либо правый = D-1 и левый < D-1), полиномиально.
Дерево -> каноническая сеть -> replay (cost == C, delay == D).

Отрицательный ответ полного DP сертифицирует r >= 1.

Проверка: на всех промежуточных точках наборов db + серии A-H сверяем
достижимость (D, h*) с фактом (size == C) и строим свидетелей для r=0.
"""
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

from fronts.cellmap.model import evaluate_rows, tree_to_rows

ROOT = Path(__file__).resolve().parent.parent


def reach_sets(p, D):
    """Множества состояний P(l,r), уровни <= D."""
    n = len(p)
    reach = [[None] * n for _ in range(n)]
    for i in range(n):
        reach[i][i] = {(p[i], 0)} if p[i] <= D else set()
    for length in range(2, n + 1):
        for lo in range(0, n - length + 1):
            hi = lo + length - 1
            st = set()
            for k in range(lo + 1, hi + 1):
                L, R = reach[lo][k - 1], reach[k][hi]
                if not L or not R:
                    continue
                rlevels = {rl for rl, _ in R}
                rmax = max(rlevels)
                for ll, lh in L:
                    ld = 1 + lh
                    # уровни 1+max(ll, rl): {1+ll} ∪ {1+rl: rl > ll}
                    if ll >= rmax:
                        lv = 1 + ll
                        if lv <= D:
                            st.add((lv, ld))
                    else:
                        st.add((1 + ll, ld)) if 1 + ll <= D else None
                        for rl in rlevels:
                            if rl > ll and 1 + rl <= D:
                                st.add((1 + rl, ld))
            reach[lo][hi] = st
    return reach


def reconstruct_iter(reach, p, D, h_star):
    """Ленивая энумерация всех деревьев с уровнем D и d_T(0)=h*.

    Множества состояний не различают E_T (задержку канонической сети),
    поэтому свидетель ищется перебором деревьев состояния с replay.
    """
    n = len(p)

    def gen(lo, hi, lv, h):
        if lo == hi:
            yield None
            return
        need = lv - 1
        for k in range(lo + 1, hi + 1):
            L, R = reach[lo][k - 1], reach[k][hi]
            l_eq = (need, h - 1) in L
            l_lt = [(ll, lh) for ll, lh in L if lh == h - 1 and ll < need]
            r_le = [(rl, rh) for rl, rh in R if rl <= need]
            r_eq = [(rl, rh) for rl, rh in R if rl == need]
            if l_eq and r_le:
                for rt_state in r_le:
                    for lt in gen(lo, k - 1, need, h - 1):
                        for rt in gen(k, hi, *rt_state):
                            yield (k, lt, rt)
            if l_lt and r_eq:
                for lt_state in l_lt:
                    for rt_state in r_eq:
                        for lt in gen(lo, k - 1, *lt_state):
                            for rt in gen(k, hi, *rt_state):
                                yield (k, lt, rt)

    yield from gen(0, n - 1, D, h_star)


def witness_r0(a, D, *, want_witness=True):
    """-> (verdict, rows, info): verdict in {'r0', 'r>=1'}."""
    p = tuple(Fraction(x) for x in a)
    n = len(p)
    from fronts.thresholds import snir_f
    C = math.ceil(snir_f(p) - D)
    h_star = 2 * n - 2 - C
    if not (0 <= h_star <= n - 1):
        return "r>=1", None, dict(C=C, h_star=h_star, reason="h* вне [0,N-1]")
    reach = reach_sets(p, D)
    if (D, h_star) not in reach[0][n - 1]:
        return "r>=1", None, dict(C=C, h_star=h_star)
    if not want_witness:
        return "r0", None, dict(C=C, h_star=h_star)
    tries = 0
    for tree in reconstruct_iter(reach, p, D, h_star):
        tries += 1
        cells = set()

        def walk(t, lo, hi):
            if t is None:
                return
            k, lt, rt = t
            cells.add((lo, hi))
            walk(lt, lo, k - 1)
            walk(rt, k, hi)

        walk(tree, 0, n - 1)
        per_row = [set() for _ in range(n)]
        for u, v in cells:
            per_row[v].add((u, v))
        rows = tree_to_rows(n, per_row)
        cost, outputs, _ = evaluate_rows(rows, p)
        if cost == C and max(outputs) == D:
            return "r0", rows, dict(C=C, h_star=h_star, tries=tries)
    raise AssertionError(
        f"r0 по достижимости, но свидетель с E_T=D не найден "
        f"(перебрано {tries} деревьев)")


def main():
    tot = agree = 0
    mism = []
    t0 = time.time()
    worst = 0.0

    def check(a, D, size, label):
        nonlocal tot, agree, worst
        tot += 1
        t = time.time()
        verdict, rows, info = witness_r0(a, D)
        dt = time.time() - t
        worst = max(worst, dt)
        C = info["C"]
        expect = "r0" if size == C else "r>=1"
        if verdict == expect:
            agree += 1
        else:
            mism.append((label, str(D), size, C, verdict))

    for f in sorted((ROOT / "db" / "exact").glob("n*/*.json")):
        rec = json.loads(f.read_text())
        if not rec["complete"]:
            continue
        a = tuple(Fraction(x) for x in rec["profile"])
        th = {k: Fraction(v) for k, v in rec["thresholds"].items()}
        for pnt in rec["points"]:
            D, size = Fraction(pnt["D"]), pnt["size"]
            if th["d_eq"] < D <= th["d_ripple"] \
                    and (D - th["d_eq"]).denominator != 1:
                check(a, D, size, f"db:{f.parent.name}/{f.stem[:6]}")

    for name in ("intermediate_exp_results.json",
                 "intermediate_exp_results_ghi.json"):
        for r in json.loads((ROOT / "experiments" / name).read_text()):
            if "error" in r:
                continue
            a = tuple(Fraction(x) for x in r["profile"])
            for pnt in r["intermediate"]:
                check(a, Fraction(pnt["D"]), pnt["size"],
                      f"{r['series']}:{r['tag'][:12]}")

    print(f"точек: {tot}, согласие (r0 <=> size==C): {agree}, "
          f"расхождений: {len(mism)}")
    print(f"время: {time.time()-t0:.0f}с, худшая точка: {worst:.2f}с")
    for x in mism[:20]:
        print("  MISMATCH:", x)


if __name__ == "__main__":
    sys.exit(main())
