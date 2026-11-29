"""Структурная проверка свидетелей r=1 (обновление 2026-11-29, §6).

Для каждой промежуточной точки (a, D) с s_=(D) = C+1 (r=1) восстанавливаем
свидетеля из минимизатора дефекта q - C = (h* - d_T(0)) + K_T = 1:

  тип (1,0): B_T = C+1, K_T = 0  ->  M = M_T (каноническая сеть);
  тип (0,1): B_T = C,   K_T = 1  ->  M = M_T + {c} (одна repair-ячейка).

Проверяем на каждом свидетеле (утверждения §6.1 и теоремы 2):
  1. размер ровно C+1, replay на a даёт задержку ровно D;
  2. gap  = H - o_{N-1}(M, b) == 0   (последний выход первичного уровня H);
  3. def  = cells(M) + H - f(b) == 1,  slack = def - gap == 1;
  4. последний выход tagged: o_{N-1}(M, b) = (H, 1)   -- (L1) для данной сети;
  5. для типа (0,1): repair существует (M_T + одна ячейка валидна, задержка H).

Отсутствие repair-ячейки или нарушение gap/slack/tagged — контрпример к
соответствующему утверждению; печатается как FAIL.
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
from fronts.cellmap.model import evaluate_rows, check_validity, network_delay
from fronts.thresholds import snir_f

ROOT = Path(__file__).resolve().parent.parent
SHAPES = {}


def shapes(n):
    if n not in SHAPES:
        SHAPES[n] = _gen_shapes(0, n - 1)
    return SHAPES[n]


def leaf_depths(sh, lo, hi, d, out):
    if sh is None:
        out[lo] = d
        return
    k, l, r = sh
    leaf_depths(l, lo, k - 1, d + 1, out)
    leaf_depths(r, k, hi, d + 1, out)


def tagged_outputs(rows, arrivals, chi):
    """(level, tag) каждого выхода: лексикографический max-plus replay."""
    a = tuple(Fraction(x) for x in arrivals)
    n = len(a)
    levels = []  # levels[x]: source y -> (level, tag)
    for x, row in enumerate(rows):
        sources = [y for y in range(x + 1) if (row >> y) & 1]
        current = {x: (a[x], 1 if x in chi else 0)}
        for k in range(len(sources) - 2, -1, -1):
            y, ell = sources[k], sources[k + 1]
            l1, t1 = current[ell]
            l2, t2 = levels[ell - 1][y]
            if l1 > l2:
                current[y] = (1 + l1, t1)
            elif l2 > l1:
                current[y] = (1 + l2, t2)
            else:
                current[y] = (1 + l1, t1 | t2)
        levels.append(current)
    return [levels[x][0] for x in range(n)]


def find_minimizers(a, D):
    """Минимизаторы дефекта: список (тип, shape, rows_T, cost_T)."""
    n = len(a)
    H = math.floor(D)
    b = tuple((av - D).__ceil__() + H for av in a)
    chi = {v for v in range(n) if (D - a[v]).denominator == 1}
    C = math.ceil(snir_f(a) - D)
    h_star = 2 * n - 2 - C
    lc, cc = {}, {}
    best = None           # минимальный дефект
    mins = []             # (defect, shape, d0, K, cost_T, rows)
    for sh in shapes(n):
        if _level(sh, b, 0, n - 1, lc) != H:
            continue
        depths = {}
        leaf_depths(sh, 0, n - 1, 0, depths)
        if not any(b[v] + depths[v] == H for v in chi):
            continue
        d0 = depths[0]
        cells = _cells(sh, 0, n - 1, cc)
        rows = _canonical_rows(cells, n)
        cost, outputs, _ = evaluate_rows(rows, b)
        K = math.ceil(max(outputs) - H)
        defect = (h_star - d0) + K
        if best is None or defect < best:
            best = defect
            mins = []
        if defect == best:
            mins.append((defect, sh, d0, K, cost, rows))
    return C, H, b, chi, best, mins


def try_repair(rows, n, b, H, C):
    """Одна ячейка c: M_T + {c} валидна, размер C+1, задержка H."""
    for x in range(1, n):
        for y in range(x):
            if (rows[x] >> y) & 1:
                continue
            rows2 = list(rows)
            rows2[x] |= 1 << y
            ok, _ = check_validity(rows2, n)
            if not ok:
                continue
            cost, outputs, _ = evaluate_rows(rows2, b)
            if cost == C + 1 and max(outputs) == H:
                return rows2
    return None


def verify_point(a, D, size):
    """-> dict с результатами проверок для одной точки."""
    n = len(a)
    C, H, b, chi, best, mins = find_minimizers(a, D)
    assert size == C + 1 and best == 1, f"ожидался r=1, получено q-C={best}"
    f_b = snir_f(b)
    res = dict(C=C, H=H, n_tagged_min=len(mins),
               type10=False, type01=False, repair=None,
               gap=None, slack=None, last_tag=None, replay_D=None,
               ok=False, fails=[])
    fails = res["fails"]

    # выбор свидетеля по типу минимизатора
    witness = None
    wtype = None
    for defect, sh, d0, K, cost, rows in mins:
        if (h_star := 2 * n - 2 - C) - d0 == 1 and K == 0:
            witness, wtype = rows, "(1,0)"
            res["type10"] = True
            break
    if witness is None:
        for defect, sh, d0, K, cost, rows in mins:
            if K == 1 and cost == C:
                res["type01"] = True
                wtype = "(0,1)"
                fixed = try_repair(rows, n, b, H, C)
                if fixed is not None:
                    witness = fixed
                    res["repair"] = True
                    break
                witness = rows  # для диагностики ниже
    if witness is None:
        fails.append("нет минимизатора типа (1,0) или (0,1)")
        return res

    cost, outputs, _ = evaluate_rows(witness, b)
    ok, msg = check_validity(witness, n)
    if not ok:
        fails.append(f"невалидный свидетель: {msg}")
    if wtype == "(0,1)" and not res["repair"]:
        fails.append("repair-ячейка не найдена")
        return res
    if cost != C + 1:
        fails.append(f"размер {cost} != C+1={C + 1}")
    if f_b != H + C:
        fails.append(f"f(b)={f_b} != H+C={H + C}")
    gap = H - outputs[-1]
    deff = cost + H - f_b
    slack = deff - gap
    res.update(gap=int(gap), slack=int(slack))
    if gap != 0:
        fails.append(f"gap={gap} != 0 (o_N-1={outputs[-1]}, H={H})")
    if deff != 1 or slack != 1:
        fails.append(f"def={deff}, slack={slack} (ожидалось 1,1)")
    tout = tagged_outputs(witness, b, chi)
    res["last_tag"] = int(tout[-1][1])
    if tout[-1] != (H, 1):
        fails.append(f"последний выход {tout[-1]} != (H={H},1) -- (L1-bad)")
    d_replay = network_delay(witness, a)
    res["replay_D"] = (d_replay == D)
    if d_replay != D:
        fails.append(f"replay на a: задержка {d_replay} != D={D}")
    res["ok"] = not fails
    return res


def collect_r1_points():
    """Все r=1 точки n<=10 из db и серий (как в effective_depth.py)."""
    pts = []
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
                C = math.ceil(snir_f(a) - D)
                if size == C + 1:
                    pts.append((a, D, size, f"db:{f.stem[:6]}"))
    for name in ("intermediate_exp_results.json",
                 "intermediate_exp_results_ghi.json"):
        for r in json.loads((ROOT / "experiments" / name).read_text()):
            if "error" in r:
                continue
            a = tuple(Fraction(x) for x in r["profile"])
            if len(a) > 10:
                continue
            for pnt in r["intermediate"]:
                D, size = Fraction(pnt["D"]), pnt["size"]
                C = math.ceil(snir_f(a) - D)
                if size == C + 1:
                    pts.append((a, D, size, f"{r['series']}:{r['tag'][:16]}"))
    return pts


def main():
    t0 = time.time()
    pts = collect_r1_points()
    print(f"r=1 точек: {len(pts)}")
    n_ok = n_fail = 0
    type_stat = {"(1,0)": 0, "(0,1)": 0}
    for a, D, size, label in pts:
        res = verify_point(a, D, size)
        if res["type10"]:
            type_stat["(1,0)"] += 1
        elif res["type01"]:
            type_stat["(0,1)"] += 1
        if res["ok"]:
            n_ok += 1
        else:
            n_fail += 1
            print(f"FAIL {label} D={D} a={tuple(str(x) for x in a)}: "
                  f"{'; '.join(res['fails'])}", flush=True)
    print(f"\nитог: {n_ok}/{len(pts)} свидетелей удовлетворяют "
          f"gap=0, slack=1, o_N-1=(H,1), replay=D")
    print(f"типы свидетелей: {type_stat}")
    print(f"время: {time.time() - t0:.0f}s")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
