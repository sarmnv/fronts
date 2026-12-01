"""Точный MILP-тест AP1 с DAG-sharing (HiGHS).

AP1(n, d, [p0..pm]): минимум ДОБАВЛЕННЫХ узлов prefix-сети, в которой
x_{m+1,m+n} на глубине <= d и x_{1,i} на глубине <= p0 (i = m+1..m+n-1).
Входы x_1..x_m на глубинах p_1..p_m, остальные на 0. Полносвязный
конструктор G над x_1..x_m (узлы (i,j), 1<=i<j<=m) -- бесплатен.

Модель:
  y_{a,b} in {0,1}  -- узел (a,b) построен (a<b; диагональ/ G фиксированы)
  z_{a,b,k}         -- узел (a,b) собран как (a,k) o (k+1,b)
  t_{a,b}           -- глубина узла (big-M связь с фанинами)

Если оптимум <= AP-1 -- найдена сеть-контрпример (выводится и реплится).
Если оптимум == AP  -- AP-значение подтверждено точно для этого
экземпляра (двойственная граница HiGHS = доказательство отсутствия
сетей меньшего размера).

Использование: ap1_milp.py [n d p0 p1 ...]  (по умолчанию 8 3 6 4 3).
"""
import functools
import sys
import time

sys.path.insert(0, "/home/work/DSE/fronts/src")
import highspy
from fronts.constructors.lin_dp import LinSolver

INF = highspy.kHighsInf
M = 14  # big-M: глубины <= 10, с запасом


@functools.lru_cache(maxsize=None)
def _g_depth_mem(a, b, p):
    m = len(p) - 1
    assert 1 <= a <= b <= m
    if a == b:
        return p[a]
    return 1 + max(_g_depth_mem(a, b - 1, p), _g_depth_mem(b, b, p))


def solve_ap1_milp(n, d, p, threads=4, cap=None):
    """cap=K: чистая feasibility-задача (сумма y <= K) вместо полной
    оптимизации."""
    m = len(p) - 1
    N = m + n
    in_depth = {i: (p[i] if 1 <= i <= m else 0) for i in range(1, N + 1)}
    free = {(i, j) for i in range(1, m + 1) for j in range(i + 1, m + 1)}

    intervals = [(a, b) for a in range(1, N + 1) for b in range(a, N + 1)]
    idx = {iv: k for k, iv in enumerate(intervals)}
    splits = [(a, b, k) for (a, b) in intervals if a < b
              for k in range(a, b)]

    # переменные: y (все интервалы), z (все сплиты), t (все интервалы)
    ny, nz = len(intervals), len(splits)
    nt = len(intervals)
    v_y = lambda iv: idx[iv]
    v_t = lambda iv: ny + nz + idx[iv]
    v_z = {}
    for s_i, (a, b, k) in enumerate(splits):
        v_z[(a, b, k)] = ny + s_i

    h = highspy.Highs()
    h.setOptionValue("output_flag", True)
    h.setOptionValue("threads", threads)
    h.setOptionValue("mip_rel_gap", 0.0)
    h.setOptionValue("primal_feasibility_tolerance", 1e-9)
    h.setOptionValue("dual_feasibility_tolerance", 1e-9)

    lower, upper, obj = [], [], []
    for iv in intervals:
        a, b = iv
        fixed = a == b or iv in free
        lower.append(1.0 if fixed else 0.0)
        upper.append(1.0)
        obj.append(0.0 if fixed else 1.0)
    for _ in splits:
        lower.append(0.0)
        upper.append(1.0)
        obj.append(0.0)
    for iv in intervals:
        a, b = iv
        if a == b:
            lower.append(float(in_depth[a]))
            upper.append(float(in_depth[a]))
        elif iv in free:
            lower.append(float(_g_depth_mem(a, b, p)))
            upper.append(float(_g_depth_mem(a, b, p)))
        else:
            lower.append(0.0)
            upper.append(float(M))
        obj.append(0.0)

    # целочисленность y и z
    n_int = ny + nz
    h.addVars(len(lower), lower, upper)
    h.changeColsIntegrality(n_int, list(range(n_int)),
                            [highspy.HighsVarType.kInteger] * n_int)
    h.changeObjectiveSense(highspy.ObjSense.kMinimize)
    for j, c in enumerate(obj):
        if c != 0.0:
            h.changeColsCost(1, [j], [c])

    rows_l, rows_u, rows_s, rows_i, rows_v = [], [], [], [], []
    def add_row(lo, up, entries):
        rows_l.append(lo)
        rows_u.append(up)
        rows_s.append(len(rows_i))
        for cj, cv in entries:
            rows_i.append(cj)
            rows_v.append(cv)

    # 1) y_{a,b} = sum_k z_{a,b,k}
    for (a, b) in intervals:
        if a == b or (a, b) in free:
            continue
        add_row(0.0, 0.0,
                [(v_y((a, b)), 1.0)] +
                [(v_z[(a, b, k)], -1.0) for k in range(a, b)])
    # 2) z <= y фанинов; 3) big-M глубины
    for (a, b, k) in splits:
        z = v_z[(a, b, k)]
        for fan in ((a, k), (k + 1, b)):
            add_row(-INF, 0.0, [(z, 1.0), (v_y(fan), -1.0)])
        add_row(1.0 - M, INF,
                [(v_t((a, b)), 1.0), (v_t((a, k)), -1.0), (z, -float(M))])
        add_row(1.0 - M, INF,
                [(v_t((a, b)), 1.0), (v_t((k + 1, b)), -1.0), (z, -float(M))])

    rows_s.append(len(rows_i))
    h.addRows(len(rows_l), rows_l, rows_u, len(rows_i), rows_s, rows_i,
              rows_v)

    # обязательные выходы: y = 1 и дедлайны через верхнюю грань t
    for iv, dl in ([((m + 1, m + n), d)] +
                   [((1, i), p[0]) for i in range(m + 1, m + n)]):
        if iv[0] == iv[1] or iv in free:
            continue
        h.changeColsBounds(1, [v_y(iv)], [1.0], [1.0])
    for iv, dl in ([((m + 1, m + n), d)] +
                   [((1, i), p[0]) for i in range(m + 1, m + n)]):
        if iv[0] < iv[1] and iv not in free:
            h.changeColsBounds(1, [v_t(iv)], [0.0], [float(dl)])
    if cap is not None:
        # feasibility: sum y <= K (FC-база и входы в цели не участвуют)
        cidx, cval = [], []
        for iv in intervals:
            if iv[0] < iv[1] and iv not in free:
                cidx.append(v_y(iv))
                cval.append(1.0)
        h.addRows(1, [-INF], [float(cap)], len(cidx),
                  [0, len(cidx)], cidx, cval)

    t0 = time.perf_counter()
    h.run()
    dt = time.perf_counter() - t0
    status = h.getModelStatus()
    sol = h.getSolution()
    info = h.getInfo()
    bound = info.mip_dual_bound
    opt = info.objective_function_value \
        if status == highspy.HighsModelStatus.kOptimal else None

    nodes = sorted(iv for iv in intervals
                   if iv[0] < iv[1] and iv not in free
                   and sol.col_value[v_y(iv)] > 0.5)
    fanins = {(a, b): k for (a, b, k) in splits
              if (a, b) in set(nodes)
              and sol.col_value[v_z[(a, b, k)]] > 0.5}
    return {"status": str(status).split(".")[-1], "optimum": opt,
            "dual_bound": bound, "wall_s": round(dt, 2),
            "nodes": nodes, "fanins": fanins, "mip_gap": info.mip_gap,
            "solver": "HiGHS (highspy)"}


def replay(nodes, n, d, p):
    """Независимая проверка найденной сети (min-fanin closure)."""
    m = len(p) - 1
    N = m + n
    avail = set(nodes) | {(i, j) for i in range(1, m + 1)
                          for j in range(i, m + 1)}
    in_depth = {i: (p[i] if 1 <= i <= m else 0) for i in range(1, N + 1)}

    @functools.lru_cache(maxsize=None)
    def depth(a, b):
        if a == b:
            return in_depth[a]
        if (a, b) not in avail:
            return None
        r = None
        for k in range(a, b):
            dl, dr = depth(a, k), depth(k + 1, b)
            if dl is not None and dr is not None:
                c = 1 + max(dl, dr)
                r = c if r is None else min(r, c)
        return r

    main_ok = depth(m + 1, m + n) is not None and depth(m + 1, m + n) <= d
    x1_ok = all(depth(1, i) is not None and depth(1, i) <= p[0]
                for i in range(m + 1, m + n))
    unfanned = [iv for iv in nodes if depth(*iv) is None]
    return main_ok, x1_ok, unfanned, len(nodes)


def main():
    args = [int(x) for x in sys.argv[1:]]
    n, d, p = args[0], args[1], tuple(args[2:])
    s = LinSolver(None)
    ap = s.solve(n, d, p)
    print(f"AP1({n},{d},{list(p)}): AP (LinSolver) = {ap}; MILP...",
          flush=True)
    r = solve_ap1_milp(n, d, p)
    print(f"status={r['status']} optimum={r['optimum']} "
          f"dual_bound={r['dual_bound']} wall={r['wall_s']}s "
          f"nodes={len(r['nodes'])}")
    if r["optimum"] is not None and r["optimum"] <= ap - 1:
        ok = replay(r["nodes"], n, d, p)
        print("сеть меньше AP найдена; replay:", ok)
        print("узлы:", r["nodes"])
    elif r["optimum"] == ap:
        ok = replay(r["nodes"], n, d, p)
        print(f"OPT={ap} для этого экземпляра (двойственная граница "
              f"исключает сети < {ap}); общая теорема отсюда не следует. "
              f"replay оптимальной сети: {ok}")
        # протокольная проверка: feasibility при K=17 и K=16
        for K in (ap, ap - 1):
            rk = solve_ap1_milp(n, d, p, cap=K)
            print(f"  feasibility K={K}: {rk['status']}")
    else:
        print("MILP не доведён до оптимума -- продлить/перезапустить.")


if __name__ == "__main__":
    main()
