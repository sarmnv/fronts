"""Дифференциальный тест критерия r=0 через округление (теория zero-slack).

Округление для промежуточной D:
    H = floor(D),  b_v = ceil(a_v - D) + H,  chi = {v : D - a_v целое}.
Утверждение:
    r=0  <=>  существует дерево T:  B_T = C (= 2N-2-d_T(0)),
              D_T(b) = H,  и tagged:  exists v in chi: b_v + d_T(v) = H.
Дополнительно на zero-slack деревьях проверяется префиксная формула
    o_x(M_T на b) = e_min(b[0..x]) + d_{T_x}(0),
где d_{T_x}(0) — глубина листа 0 в дереве вычисления выхода x.

Сверка с сертифицированными s_= по db и сериям A-H (n <= 10).
"""
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

from fronts.constructors.intermediate_q import (
    _gen_shapes, _level, _cells, _canonical_rows,
)
from fronts.cellmap.model import evaluate_rows
from fronts.thresholds import snir_f

ROOT = Path(__file__).resolve().parent.parent


def leaf_depths(sh, lo, hi, d, out):
    if sh is None:
        out[lo] = d
        return
    k, left, right = sh
    leaf_depths(left, lo, k - 1, d + 1, out)
    leaf_depths(right, k, hi, d + 1, out)


def depth0_of_outputs(rows, n):
    """d_{T_x}(0) для каждого выхода x: глубина листа 0 в дереве вычисления."""
    # восстановим деревья вычисления по структуре evaluate_rows
    # current[y] (строка x) = 1 + max(current[ell], levels[ell-1][y])
    # levels[x][y] = дерево: узел(left=levels[ell-1][y], right=current[ell])
    NEG = float("-inf")
    d0 = []          # d0[x][y] = глубина листа 0 в дереве levels[x][y]
    for x in range(n):
        row = rows[x]
        sources = [y for y in range(x + 1) if (row >> y) & 1]
        cur = {x: (0 if x == 0 else NEG)}      # дерево a[x]: лист x
        curd = dict(cur)
        for k in range(len(sources) - 2, -1, -1):
            y, ell = sources[k], sources[k + 1]
            # current[y] = узел(left=levels[ell-1][y], right=current[ell])
            curd[y] = 1 + max(d0[ell - 1][y], curd[ell])
        d0.append(curd)
    return [d0[x][0] for x in range(n)]


def e_min(prof):
    return max(prof[0], max((prof[v] - v + 1 for v in range(len(prof))),
                            default=Fraction(0)))


def test_point(a, D, size, stats, check_formula):
    n = len(a)
    H = math.floor(D)
    b = tuple((av - D).__ceil__() + H for av in a)
    chi = {v for v in range(n) if (D - a[v]).denominator == 1}
    C = math.ceil(snir_f(a) - D)
    h_star = 2 * n - 2 - C
    f_b = snir_f(b)
    if f_b - H != C:
        stats["f_b_mismatch"] += 1

    shapes = _gen_shapes(0, n - 1)
    lc = {}
    found_tagged = False
    zsl_trees = 0
    formula_bad = 0
    for sh in shapes:
        if _level(sh, b, 0, n - 1, lc) != H:
            continue
        depths = {}
        leaf_depths(sh, 0, n - 1, 0, depths)
        if depths[0] != h_star:
            continue
        zsl_trees += 1
        if any(b[v] + depths[v] == H for v in chi):
            found_tagged = True
        if check_formula:
            cells = _cells(sh, 0, n - 1, {})
            rows = _canonical_rows(cells, n)
            cost, outputs, _ = evaluate_rows(rows, b)
            d0s = depth0_of_outputs(rows, n)
            for x in range(n):
                if outputs[x] != e_min(b[:x + 1]) + d0s[x]:
                    formula_bad += 1
    pred_r0 = found_tagged
    actual_r0 = (size == C)
    stats["points"] += 1
    stats["zsl_trees"] += zsl_trees
    stats["formula_bad"] += formula_bad
    if pred_r0 != actual_r0:
        stats["mismatch"] += 1
        stats["examples"].append((str(D), size, C, pred_r0))
    return pred_r0, actual_r0


def main():
    stats = dict(points=0, mismatch=0, zsl_trees=0, formula_bad=0,
                 f_b_mismatch=0, examples=[])
    t0 = time.time()
    n_formula_checked = 0

    for f in sorted((ROOT / "db" / "exact").glob("n*/*.json")):
        rec = json.loads(f.read_text())
        if not rec["complete"]:
            continue
        a = tuple(Fraction(x) for x in rec["profile"])
        if len(a) > 10:
            continue
        th = {k: Fraction(v) for k, v in rec["thresholds"].items()}
        for pnt in rec["points"]:
            D, size = Fraction(pnt["D"]), pnt["size"]
            if th["d_eq"] < D <= th["d_ripple"] \
                    and (D - th["d_eq"]).denominator != 1:
                test_point(a, D, size, stats, check_formula=True)
                n_formula_checked += 1

    for name in ("intermediate_exp_results.json",
                 "intermediate_exp_results_ghi.json"):
        for r in json.loads((ROOT / "experiments" / name).read_text()):
            if "error" in r:
                continue
            a = tuple(Fraction(x) for x in r["profile"])
            if len(a) > 10:
                continue
            for pnt in r["intermediate"]:
                # формулу проверяем на подвыборке (первые 60 точек)
                cf = n_formula_checked < 60
                test_point(a, Fraction(pnt["D"]), pnt["size"], stats, cf)
                n_formula_checked += cf

    print(f"точек: {stats['points']}  ({time.time()-t0:.0f}s)")
    print(f"расхождений критерия (tagged <=> r=0): {stats['mismatch']}")
    print(f"zero-slack деревьев всего: {stats['zsl_trees']}")
    print(f"нарушений префиксной формулы (на {n_formula_checked} точках): "
          f"{stats['formula_bad']}")
    print(f"расхождений f(b)-H == C: {stats['f_b_mismatch']}")
    for e in stats["examples"][:10]:
        print("  MISMATCH:", e)


if __name__ == "__main__":
    sys.exit(main())
