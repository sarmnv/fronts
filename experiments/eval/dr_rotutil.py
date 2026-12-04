"""Общие помощники для TallBoundary / DEx атласов (задание теоретика
2026-12-02): вращения с позициями, метрики деревьев, первый
descending-шаг (теорема 15 / лемма 20), DomIns-анализ.

Labeled tree: int (лист) или (left, right).
"""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import dr_core as dr
from dr_some_min_atlas import to_labeled, labeled_cells, labeled_depths, \
    labeled_str


# ------------------------------------------------------- rotations

def leaf_span(node):
    if isinstance(node, int):
        return node, node
    llo, _ = leaf_span(node[0])
    _, rhi = leaf_span(node[1])
    return llo, rhi


def rotations_pos(t):
    """[(new_tree, path, direction, span)]; 'R': ((A,B),C)->(A,(B,C)),
    'L': (A,(B,C))->((A,B),C).  span — листья повёрнутого узла."""
    out = []

    def rebuild(node, p, new_sub):
        if not p:
            return new_sub
        if p[0] == 0:
            return (rebuild(node[0], p[1:], new_sub), node[1])
        return (node[0], rebuild(node[1], p[1:], new_sub))

    def rec(node, path):
        if isinstance(node, int):
            return
        l, r = node
        if isinstance(l, tuple):
            a, bb = l
            out.append((rebuild(t, path, (a, (bb, r))), tuple(path), "R",
                        leaf_span(node)))
        if isinstance(r, tuple):
            bb, c = r
            out.append((rebuild(t, path, ((l, bb), c)), tuple(path), "L",
                        leaf_span(node)))
        rec(l, path + [0])
        rec(r, path + [1])

    rec(t, [])
    return out


def shortest_rotation_path(t_from, t_to):
    """Один кратчайший путь BFS.  Возвращает список шагов
    [(tree, pos, direction, span)] — шаг 0 это исходное дерево
    (pos=None); либо None, если пути нет."""
    start, goal = labeled_str(t_from), labeled_str(t_to)
    if start == goal:
        return [(t_from, None, None, None)]
    prev = {start: (None, t_from, None, None, None)}
    dq = deque([t_from])
    while dq:
        cur = dq.popleft()
        for nb, pos, drc, span in rotations_pos(cur):
            key = labeled_str(nb)
            if key in prev:
                continue
            prev[key] = (labeled_str(cur), nb, pos, drc, span)
            if key == goal:
                steps = []
                k = goal
                while k is not None:
                    p, tree, pp, dd, ss = prev[k]
                    steps.append((tree, pp, dd, ss))
                    k = p
                steps.reverse()
                return steps
            dq.append(nb)
    return None


# ------------------------------------------------------- tree metrics

def step_metrics(t, b, H, v):
    """Полные метрики дерева для задачи (b, H, v)."""
    cells, _, _ = labeled_cells(t)
    n = len(b)
    rows = dr.cells_to_rows(cells, n)
    o = dr.eval_int(rows, b)[1]
    d = labeled_depths(t)
    depths = tuple(d[i] for i in range(n))
    B = sum(r.bit_count() - 1 for r in rows)
    D, E = o[-1], max(o)
    K = E - H
    S = sum(max(x - H, 0) for x in o)
    return {"tree": labeled_str(t), "depths": list(depths),
            "outputs": list(o), "rows": [hex(r) for r in rows],
            "B": B, "D": D, "E": E, "K": K, "S": S, "side": S - K,
            "p_H": B + max(K, 0),
            "excess_rows": [x for x in range(n) if o[x] > H],
            "crit_leaves": [i for i in range(n) if b[i] + depths[i] == H],
            "q_admissible": bool(D == H and b[v] + depths[v] == H),
            "tagged_crit": bool(b[v] + depths[v] == H)}


def path_with_metrics(t_from, t_to, b, H, v):
    steps = shortest_rotation_path(t_from, t_to)
    if steps is None:
        return None
    out = []
    for tree, pos, drc, span in steps:
        m = step_metrics(tree, b, H, v)
        m["rot_pos"] = list(pos) if pos is not None else None
        m["rot_dir"] = drc
        m["rot_span"] = list(span) if span is not None else None
        out.append(m)
    return out


# ------------------------------------------------------- levels / descent

def levels_of(rows, b):
    """Полные внутренние уровни L(x, y) для активных источников."""
    levels = []
    for x, row in enumerate(rows):
        srcs = [y for y in range(x + 1) if (row >> y) & 1]
        cur = {x: b[x]}
        for k in range(len(srcs) - 2, -1, -1):
            y, ell = srcs[k], srcs[k + 1]
            cur[y] = 1 + max(cur[ell], levels[ell - 1][y])
        levels.append(cur)
    return levels


def bare(row, x):
    return row == ((1 << x) | 1)


def first_descent(rows, b, H):
    """Первый descending-шаг теоремы 15 по текущей сети.
    None, если excess нет."""
    n = len(b)
    _, o = dr.eval_int(rows, b)
    xs = [x for x in range(n) if o[x] > H]
    if not xs:
        return None
    x = max(xs)
    lev = levels_of(rows, b)
    pos_srcs = [y for y in range(1, x + 1) if (rows[x] >> y) & 1]
    z = min(pos_srcs) if pos_srcs else x
    w_srcs = [y for y in range(1, z) if (rows[z - 1] >> y) & 1]
    w = min(w_srcs) if w_srcs else z - 1
    A = lev[x][z]
    B = lev[z - 1][w]
    ox = o[x]
    return {"x": x, "z": z, "w": w, "A": A, "B": B, "o_x": ox,
            "o_wm1": o[w - 1] if w >= 1 else None,
            "exact_descent": bool(A <= ox - 3 and B <= ox - 3)}


# ------------------------------------------------------- DomIns

def domins_candidates(rows, b):
    """Все соседние вставки (x, x-1) с голыми строками x-1, x."""
    lev = levels_of(rows, b)
    out = []
    for x in range(2, len(b)):
        if (rows[x] >> (x - 1)) & 1:
            continue
        if not bare(rows[x - 1], x - 1) or not bare(rows[x], x):
            continue
        Q = lev[x - 2][0]
        out.append({"x": x, "Q": Q,
                    "P": 1 + max(b[x], b[x - 1]),
                    "L_xm1_0": lev[x - 1][0], "L_x_0": lev[x][0],
                    "domination": bool(Q >= 1 + max(b[x], b[x - 1]))})
    return out


def insert_measure(rows, b, H, x, proper_T):
    """Вставка (x, x-1): replay, сохранение последнего дерева, Delta S."""
    n = len(b)
    new = list(rows)
    new[x] |= 1 << (x - 1)
    new = tuple(new)
    _, ot_new = dr.eval_int(new, b)
    _, ot_old = dr.eval_int(rows, b)
    S_old = sum(max(t - H, 0) for t in ot_old)
    S_new = sum(max(t - H, 0) for t in ot_new)
    cells = frozenset((y, xx) for xx, r in enumerate(new)
                      for y in range(xx + 1) if (r >> y) & 1)
    tree_ok = dr.last_tree_mask(cells, n) == proper_T
    return {"rows_after": [hex(r) for r in new],
            "outputs_after": list(ot_new),
            "S_before": S_old, "S_after": S_new,
            "delta_S": S_old - S_new,
            "dropped_rows": [i for i in range(n)
                             if ot_old[i] > H and ot_new[i] < ot_old[i]],
            "tree_preserved": bool(tree_ok)}


def tallboundary_form(rows, b, H, a):
    """Классификация первого residual-шага после DomIns-вставки (a,a-1).
    Возвращает dict с form in {residual_empty, exact_descent, self,
    companion, unexpected}."""
    lev = levels_of(rows, b)
    Q = lev[a - 2][0]
    P = 1 + max(b[a], b[a - 1])
    new = list(rows)
    new[a] |= 1 << (a - 1)
    new = tuple(new)
    step = first_descent(new, b, H)
    rec = {"a": a, "Q": Q, "P": P, "step": step}
    if step is None:
        rec["form"] = "residual_empty"
    elif step["exact_descent"]:
        rec["form"] = "exact_descent"
    elif step["x"] == a:
        rec["form"] = "self"
        rec["form_ok"] = bool(Q == H)
    elif step["z"] - 1 == a:
        rec["form"] = "companion"
        rec["form_ok"] = bool(Q == H - 1 and step["B"] == P)
    else:
        rec["form"] = "unexpected"
    return rec


# ------------------------------------------------------- excess chains

def excess_chains(rows, b, H):
    """Все excess-строки и цепь предшественников (FirstSource) от
    наибольшей excess-строки вниз до уровня H."""
    n = len(b)
    _, o = dr.eval_int(rows, b)
    excess = [x for x in range(n) if o[x] > H]
    chain = []
    if excess:
        x = max(excess)
        expected = o[x]
        # лестница (ExChain) вниз до базы уровня H-1 включительно
        while x > 0 and o[x] == expected and o[x] >= H - 1:
            pos = [y for y in range(1, x + 1) if (rows[x] >> y) & 1]
            z = min(pos) if pos else x
            chain.append({"row": x, "o": o[x], "z": z})
            x = z - 1
            expected -= 1
    return {"excess_rows": excess, "first_chain": chain}


# ------------------------------------------------------- rotation interface

def node_by_path(t, pos):
    node = t
    for p in pos:
        node = node[p]
    return node


def rot_subtree_spans(node, direction):
    """Интервалы A, B, C, I для вращения в узле node.
    R: ((A,B),C)->(A,(B,C));  L: (A,(B,C))->((A,B),C)."""
    if direction == "R":
        A, B = node[0]
        C = node[1]
    else:
        A = node[0]
        B, C = node[1]
    return (leaf_span(A), leaf_span(B), leaf_span(C), leaf_span(node))


def tree_rows(t, n):
    cells, _, _ = labeled_cells(t)
    return dr.cells_to_rows(cells, n)


def rotation_interface(t, t_after, pos, direction, b, H):
    """Полный интерфейс одного вращения (леммы 21/22).

    Возвращает alpha, beta, gamma, P, l, eps, U_T, U_R, V_T, V_R,
    проверки формул (RotLevels)/(RotMid)/(LeftMid)/(LeftRoot),
    условия (LeftDrop)/(LeftStable), U_R<=U_T, V_R<=V_T,
    d (падение суммарного excess), упавшие excess-строки,
    outputs до/после."""
    n = len(b)
    node = node_by_path(t, pos)
    (lo_A, hi_A), (lo_B, hi_B), (lo_C, hi_C), (lo_I, hi_I) = \
        rot_subtree_spans(node, direction)
    rows_T = tree_rows(t, n)
    rows_R = tree_rows(t_after, n)
    lev_T = levels_of(rows_T, b)
    lev_R = levels_of(rows_R, b)
    _, o_T = dr.eval_int(rows_T, b)
    _, o_R = dr.eval_int(rows_R, b)
    alpha = lev_T[hi_A][lo_A]
    beta = lev_T[hi_B][lo_B]
    gamma = lev_T[hi_C][lo_C]
    V_T = lev_T[hi_I][lo_I]
    V_R = lev_R[hi_I][lo_I]
    l = lo_I
    P = o_T[l - 1] if l > 0 else None
    U_T = o_T[hi_B]
    U_R = o_R[hi_B]
    eps = 1 if lo_I == 0 else 0
    d = sum(max(x - H, 0) for x in o_T) - sum(max(x - H, 0) for x in o_R)
    dropped = [x for x in range(n) if o_T[x] > H and o_R[x] < o_T[x]]

    rec = {"pos": list(pos), "dir": direction,
           "span": [lo_I, hi_I], "spans_ABC": [[lo_A, hi_A],
                                               [lo_B, hi_B],
                                               [lo_C, hi_C]],
           "alpha": alpha, "beta": beta, "gamma": gamma,
           "l": l, "P": P, "eps": eps,
           "U_T": U_T, "U_R": U_R, "V_T": V_T, "V_R": V_R,
           "d": d, "dropped_excess_rows": dropped,
           "outputs_before": list(o_T), "outputs_after": list(o_R),
           "u_le": bool(U_R <= U_T), "v_le": bool(V_R <= V_T)}
    if direction == "R":
        f_V = (V_T == max(alpha + 2, beta + 2, gamma + 1) and
               V_R == max(alpha + 1, beta + 2, gamma + 2))
        if l == 0:
            f_U = (U_T == U_R)
        else:
            f_U = (U_T == max(alpha + 2, beta + 2, P + 1) and
                   U_R == max(alpha + 2, beta + 1, P + 2))
        rec["formula_ok"] = bool(f_V and f_U)
    else:
        f_V = (V_T == max(alpha + 1, beta + 2, gamma + 2) and
               V_R == max(alpha + 2, beta + 2, gamma + 1))
        if l == 0:
            f_U = (U_T == U_R)
        else:
            f_U = (U_T == max(alpha + 2, beta + 1, P + 2) and
                   U_R == max(alpha + 2, beta + 2, P + 1))
        rec["formula_ok"] = bool(f_V and f_U)
        rec["left_drop"] = bool(P is not None and
                                P >= max(alpha, beta) + 2 and P + 2 > H)
        rec["left_stable"] = bool(alpha <= max(beta, gamma) and
                                  gamma <= max(alpha, beta))
    return rec


def step_certificate(interface, direction, m_before, m_after):
    """Покрыт ли шаг леммой 21 (R-сертификат) или леммой 22 (L-сертификат).
    m_before/m_after — метрики деревьев (нужны K, q_admissible)."""
    it = interface
    if direction == "R":
        cert = (it["u_le"] and it["v_le"] and m_after["q_admissible"]
                and m_after["K"] == m_before["K"] - it["eps"]
                and it["d"] >= it["eps"] + 1)
        return {"R_CERT": bool(cert)}
    if direction == "L" and it["l"] > 0:
        cert = (it["left_drop"] and it["left_stable"]
                and m_after["q_admissible"])
        return {"L_CERT": bool(cert)}
    return {"L_CERT": False, "R_CERT": False}
