"""AP1-свидетели и их независимая проверка (задание теоретика, 2026-12-01).

AP1(n, d, [p0..pm]): минимум ДОБАВЛЕННЫХ узлов, чтобы вычислить
x_{m+1,m+n} на глубине <= d и x_{1,i} на глубине <= p0 для
i = m+1..m+n-1; входы x_1..x_m на глубинах p_1..p_m, остальные на 0.

Для каждого экземпляра:
  1. значение LinSolver.solve + таблица стоимостей ветвей (i, j);
  2. реконструкция AP-сети (только добавленные ячейки);
  3. независимый replay: min-глубина каждой ячейки по доступным
     сигналам (ячейки + полностью связанный конструктор G + входы);
  4. проверка обоих ограничений AP1.

Глубины бесплатных узлов конструктора (и ценообразование DP):

    depth(x_{j,m}) = p_j + 1 (j < m);  depth(x_{m,m}) = p_m (сырой вход).

Оговорка j=m обязательна: оптимальные ветви обоих экземпляров её
используют. Заметка: replay здесь -- НЕзависимая проверка, и индексация
глубин входов легко ломается (x_i на глубине p_i, i = 1..m; p_0 --
дедлайн выходов, НЕ глубина входа). С неверной индексацией x_{1,i}
искусственно получаются глубины p0+2. С корректной индексацией оба
экземпляра проходят проверку полностью (main-выход точно на бюджете,
x_{1,m+n-1} -- ровно p0).

Статус результата: AP-значения и свидетели подтверждены; существование
не-AP-сети меньшего размера -- отдельный вопрос (см. ap1_milp.py:
для AP1(8,3,[6,4,3]) MILP даёт OPT=17, K=16 -- UNSAT).

Вывод: out/ap1_witness.json + отчёт в stdout.
"""
import functools
import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/work/DSE/fronts/src")
from fronts.constructors.lin_dp import LinSolver, enumerate_j, \
    depth_xjm, INF

OUT = Path("/home/work/DSE/fronts/experiments/eval/out/ap1_witness.json")

INSTANCES = [
    {"n": 14, "d": 4, "p": (8, 6, 4), "note": "исходный разбор (не точный перебор)"},
    {"n": 8, "d": 3, "p": (6, 4, 3), "note": "уменьшенный тест"},
]


def branch_table(s, n, d, p):
    """Полная таблица стоимостей ветвей (i, j) корневого сплита."""
    m = len(p) - 1
    rows = []
    for i in range(m + 1, m + n):
        left = s.solve(i - m, d - 1, p, 0)
        for j in enumerate_j(p):
            dx = depth_xjm(p, j)
            rp = p[:j] + (dx, d - 1)
            right = s.solve(m + n - i, d - 1, rp, i - m)
            step = j + 1
            tot = step + left + right \
                if left < INF and right < INF else INF
            rows.append({"i": i, "j": j, "step": step,
                         "left": None if left >= INF else left,
                         "right": None if right >= INF else right,
                         "total": None if tot >= INF else tot})
    return rows


def replay(cells, n, d, p):
    """Min-глубина каждого сигнала по доступным фанинам.

    Доступны: добавленные ячейки, конструктор G (x_{i,j}, 1<=i<=j<=m),
    входы (a==b) на глубинах p_1..p_m / 0.
    """
    m = len(p) - 1
    N = m + n
    avail = set(cells) | {(i, j) for i in range(1, m + 1)
                          for j in range(i, m + 1)}
    in_depth = {i: (p[i] if 1 <= i <= m else 0)
                for i in range(1, N + 1)}

    @functools.lru_cache(maxsize=None)
    def depth(a, b):
        if a == b:
            return in_depth[a]
        if (a, b) not in avail:
            return None
        bestd = None
        for k in range(a, b):
            dl, dr = depth(a, k), depth(k + 1, b)
            if dl is not None and dr is not None:
                cand = 1 + max(dl, dr)
                if bestd is None or cand < bestd:
                    bestd = cand
        return bestd

    d_main = depth(m + 1, m + n)
    x1 = {str(i): depth(1, i) for i in range(m + 1, m + n)}
    unfanned = sorted((a, b) for (a, b) in cells
                      if depth(a, b) is None)
    return d_main, x1, unfanned, depth


def run_instance(n, d, p, note):
    m = len(p) - 1
    s = LinSolver(None)
    best = s.solve(n, d, p)
    cells = s.reconstruct(n, d, p)
    table = branch_table(s, n, d, p)
    d_main, x1, unfanned, _ = replay(cells, n, d, p)
    main_ok = d_main is not None and d_main <= d
    x1_ok = all(v is not None and v <= p[0] for v in x1.values())
    row = {
        "instance": f"AP1({n},{d},{list(p)})", "note": note,
        "ap_value": best, "cells": len(cells),
        "cell_set": sorted(cells),
        "branches": table,
        "depth_main": d_main, "main_ok": main_ok,
        "depth_x1": x1, "x1_ok": x1_ok,
        "unfanned_cells": unfanned,
    }
    print(f"== AP1({n},{d},{list(p)}) -- {note} ==")
    print(f"  AP value (added nodes): {best} | cells: {len(cells)}")
    print(f"  depth x_{m+1},{m+n}: {d_main} (budget {d}):",
          "OK" if main_ok else "FAIL")
    print(f"  x_1i <= p0={p[0]}: {'OK' if x1_ok else 'FAIL'} "
          f"(max {max(x1.values())})")
    print(f"  cells without fanin: {len(unfanned)}")
    print(f"  optimal branches: "
          f"{[(b['i'], b['j']) for b in table if b['total'] == best]}")
    return row


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = [run_instance(x["n"], x["d"], x["p"], x["note"])
            for x in INSTANCES]
    OUT.write_text(json.dumps(rows, indent=1))
    print(f"\nwritten: {OUT}")


if __name__ == "__main__":
    main()
