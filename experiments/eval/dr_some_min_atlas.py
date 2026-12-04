"""Атлас SOME_MIN: пары оптимальных свидетелей (задание 1 теоретика,
2026-12-02).

Для каждой SOME_MIN-задачи из dr_lasttree.jsonl:
  - оптимальный tagged-свидетель с q-минимизаторным последним деревом
    T_min и с не-минимизаторным T_out (полные CellMap);
  - q, K, gamma, S минимизатора; содержит ли минимизаторная сеть
    каноническую базу M_Tmin (тогда явный ремонт X, |X| vs gamma);
  - для T_out: B, K, S, p_H, delta_p = p_H - q (древесная переплата),
    содержит ли сеть базу M_Tout и размер augmentation;
  - вращательный путь T_out -> T_min (ассоциативные повороты) с
    метриками D, E, K, B, p_H, tagged-критичностью на каждом шаге;
  - граф одноячеечных обменов между всеми оптимальными сетями задачи
    (рёбра: симметрическая разность из одной удалённой и одной
    добавленной ячейки): связность минимизаторной и внешней сторон.

Агрегаты: типы поворотов, частые пары (удалена, добавлена), доля сетей
без вложенной базы.

Run: .venv/bin/python -u experiments/eval/dr_some_min_atlas.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import dr_core as dr

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")

# ------------------------------------------------------ labeled trees
# labeled tree: int (лист) или (left, right)


def to_labeled(t, lo, hi):
    if t is None:
        return lo
    k, left, right = t
    return (to_labeled(left, lo, k - 1), to_labeled(right, k, hi))


def labeled_cells(t, lo=None, hi=None):
    """Ячейки (u=lo, v=hi) внутренних вершин; возвращает (cells, lo, hi)."""
    if isinstance(t, int):
        return frozenset(), t, t
    lc, llo, lhi = labeled_cells(t[0])
    rc, rlo, rhi = labeled_cells(t[1])
    return lc | rc | frozenset({(llo, rhi)}), llo, rhi


def labeled_depths(t, d=0, acc=None):
    if acc is None:
        acc = {}
    if isinstance(t, int):
        acc[t] = d
        return acc
    labeled_depths(t[0], d + 1, acc)
    labeled_depths(t[1], d + 1, acc)
    return acc


def labeled_str(t):
    if isinstance(t, int):
        return "0"
    return f"({labeled_str(t[0])},{labeled_str(t[1])})"


def rotations(t):
    """Все деревья, полученные одним ассоциативным поворотом."""
    out = []

    def rec(node, path):
        if isinstance(node, int):
            return
        l, r = node
        # поворот вправо: ((A,B),C) -> (A,(B,C))
        if isinstance(l, tuple):
            a, bb = l
            out.append(rebuild(path, ((a, (bb, r)),)))
        # поворот влево: (A,(B,C)) -> ((A,B),C)
        if isinstance(r, tuple):
            bb, c = r
            out.append(rebuild(path, (((l, bb), c),)))
        rec(l, path + [0])
        rec(r, path + [1])

    def rebuild(path, new_sub):
        # копия t с заменой поддерева по path на new_sub[0]
        def go(node, p):
            if not p:
                return new_sub[0]
            if p[0] == 0:
                return (go(node[0], p[1:]), node[1])
            return (node[0], go(node[1], p[1:]))
        return go(t, path)

    rec(t, [])
    return out


def rotation_path(t_from, t_to, b, H, v):
    """BFS по графу поворотов; метрики каждого шага."""
    start = labeled_str(t_from)
    goal = labeled_str(t_to)
    if start == goal:
        return []
    prev = {start: (None, t_from)}
    dq = deque([t_from])
    while dq:
        cur = dq.popleft()
        for nb in rotations(cur):
            key = labeled_str(nb)
            if key in prev:
                continue
            prev[key] = (labeled_str(cur), nb)
            if key == goal:
                # восстановить путь
                path = []
                k = goal
                while k is not None:
                    p, tree = prev[k]
                    path.append(tree)
                    k = p
                path.reverse()
                return [tree_metrics(x, b, H, v) for x in path]
            dq.append(nb)
    return None


def tree_metrics(t, b, H, v):
    cells, _, _ = labeled_cells(t)
    n = len(b)
    rows = dr.cells_to_rows(cells, n)
    o = dr.eval_int(rows, b)[1]
    d = labeled_depths(t)
    depths = tuple(d[i] for i in range(n))
    B = sum(r.bit_count() - 1 for r in rows)
    D = o[-1]
    E = max(o)
    K = E - H
    return {
        "depths": list(depths), "tree": labeled_str(t),
        "D": D, "E": E, "K": K, "B": B, "p_H": B + max(K, 0),
        "tagged_crit": b[v] + depths[v] == H,
        "q_admissible": D == H and b[v] + depths[v] == H,
    }


# ------------------------------------------------------------ main


def cells_of_rows(rows, n):
    return frozenset((x, y) for x, r in enumerate(rows)
                     for y in range(x + 1) if (r >> y) & 1)


def main():
    t0 = time.time()
    src = sys.argv[1] if len(sys.argv) > 1 else "dr_lasttree.jsonl"
    suffix = sys.argv[2] if len(sys.argv) > 2 else ""
    tasks = []
    for l in open(OUT / src):
        r = json.loads(l)
        if r["class"] == "SOME_MIN":
            tasks.append((tuple(r["b"]), r["H"], r["v"]))
    print(f"SOME_MIN задач: {len(tasks)} (из {src})", flush=True)

    atlas = []
    agg = {
        "contains_base_min": 0, "no_base_min": 0,
        "contains_base_out": 0, "no_base_out": 0,
        "X_eq_gamma": 0, "X_gt_gamma": 0,
        "same_component": 0, "diff_component": 0,
        "delta_p": Counter(), "aug_out_minus_gamma": Counter(),
        "rotation_len": Counter(), "rotation_patterns": Counter(),
        "exchange_pairs": Counter(),
    }

    for b, H, v in tasks:
        o = dr.ProfileOracle(b)
        n = o.n
        bplus = tuple(x + (1 if i == v else 0) for i, x in enumerate(b))
        delays = o.net_delays()
        dplus = [max(dr.eval_int(rows, bplus)[1])
                 for _, rows, _, _ in o.wd.nets]
        cands = [(cost, rows, ltm)
                 for (cost, rows, cmask, ltm), d, dp
                 in zip(o.wd.nets, delays, dplus)
                 if d <= dp - 1 and dp - 1 == H]
        s = min(c for c, _, _ in cands)
        opt = [(rows, ltm) for c, rows, ltm in cands if c == s]

        mins, q = o.minimizers(H, v)
        min_rows_set = {tuple(m.rows) for m in mins}
        proper_of_rows = {tuple(tr[2]): tr[5] for tr in o.wd.trees}
        mm = {proper_of_rows[r] for r in min_rows_set}
        min_side = [(rows, ltm) for rows, ltm in opt if ltm in mm]
        out_side = [(rows, ltm) for rows, ltm in opt if ltm not in mm]

        # --- минимизаторная сторона ---
        m_rows, m_ltm = min_side[0]
        m_tree = next(tr for tr in o.wd.trees if tr[5] == m_ltm)
        m_min = next(m for m in mins if tuple(m.rows) == tuple(m_tree[2]))
        m_cells = cells_of_rows(m_rows, n)
        base_cells = cells_of_rows(m_tree[2], n)
        contains_min = base_cells <= m_cells
        X = sorted(m_cells - base_cells) if contains_min else None
        if contains_min:
            agg["contains_base_min"] += 1
            agg["X_eq_gamma" if len(X) == m_min.gamma
                else "X_gt_gamma"] += 1
        else:
            agg["no_base_min"] += 1

        # --- внешняя сторона ---
        o_rows, o_ltm = out_side[0]
        o_tree = next(tr for tr in o.wd.trees if tr[5] == o_ltm)
        o_cells = cells_of_rows(o_rows, n)
        obase_cells = cells_of_rows(o_tree[2], n)
        contains_out = obase_cells <= o_cells
        aug_out = sorted(o_cells - obase_cells) if contains_out else None
        om = tree_metrics(to_labeled(o_tree[0], 0, n - 1), b, H, v)
        if contains_out:
            agg["contains_base_out"] += 1
        else:
            agg["no_base_out"] += 1
        agg["delta_p"][om["p_H"] - q] += 1
        if contains_out and X is not None:
            agg["aug_out_minus_gamma"][len(aug_out) - len(X)] += 1

        # --- вращательный путь ---
        t_from = to_labeled(o_tree[0], 0, n - 1)
        t_to = to_labeled(m_tree[0], 0, n - 1)
        path = rotation_path(t_from, t_to, b, H, v)
        if path is not None:
            agg["rotation_len"][len(path) - 1] += 1
            for st in path[1:-1]:
                agg["rotation_patterns"][(st["B"], st["K"],
                                          st["tagged_crit"])] += 1

        # --- граф одноячеечных обменов ---
        cellsets = [cells_of_rows(rows, n) for rows, _ in opt]
        m_idx = opt.index((m_rows, m_ltm))
        o_idx = opt.index((o_rows, o_ltm))
        adj = defaultdict(list)
        for i in range(len(cellsets)):
            for j in range(i + 1, len(cellsets)):
                diff = cellsets[i] ^ cellsets[j]
                if len(diff) == 2:
                    adj[i].append(j)
                    adj[j].append(i)
                    rem = next(iter(cellsets[i] - cellsets[j]))
                    add = next(iter(cellsets[j] - cellsets[i]))
                    agg["exchange_pairs"][(rem, add)] += 1
        # компоненты
        comp = {}
        for i in range(len(cellsets)):
            if i in comp:
                continue
            cid = len(set(comp.values()))
            dq = deque([i])
            comp[i] = cid
            while dq:
                u = dq.popleft()
                for w in adj[u]:
                    if w not in comp:
                        comp[w] = cid
                        dq.append(w)
        same = comp[m_idx] == comp[o_idx]
        agg["same_component" if same else "diff_component"] += 1

        atlas.append({
            "b": list(b), "H": H, "v": v, "s_tagged": s, "q": q,
            "n_optimal": len(opt), "n_min_side": len(min_side),
            "n_out_side": len(out_side),
            "minimizer": {"depths": list(m_min.depths),
                          "tree": m_min.tree, "B": m_min.B, "K": m_min.K,
                          "S": m_min.S, "gamma": m_min.gamma},
            "min_net": {"rows": [hex(r) for r in m_rows],
                        "contains_base": contains_min,
                        "X": [list(c) for c in X] if X else None,
                        "X_size": len(X) if X else None},
            "out_net": {"rows": [hex(r) for r in o_rows],
                        "last_tree_depths": om["depths"],
                        "last_tree": om["tree"],
                        "B": om["B"], "K": om["K"], "p_H": om["p_H"],
                        "delta_p": om["p_H"] - q,
                        "contains_base": contains_out,
                        "aug": [list(c) for c in aug_out]
                        if aug_out else None,
                        "aug_size": len(aug_out)
                        if aug_out is not None else None},
            "rotation_path": path,
            "exchange": {"same_component": same,
                         "n_nets": len(opt),
                         "min_comp_size": sum(
                             1 for c in comp.values()
                             if c == comp[m_idx]),
                         "out_comp_size": sum(
                             1 for c in comp.values()
                             if c == comp[o_idx])},
        })

    (OUT / f"dr_some_min_atlas{suffix}.json").write_text(
        json.dumps(atlas, indent=1))
    lines = [
        "# Атлас SOME_MIN (116 задач)",
        "",
        f"- минимизаторная сеть содержит базу M_Tmin: "
        f"{agg['contains_base_min']}, не содержит: {agg['no_base_min']}",
        f"- |X| == gamma: {agg['X_eq_gamma']}, |X| > gamma: "
        f"{agg['X_gt_gamma']}",
        f"- внешняя сеть содержит базу M_Tout: "
        f"{agg['contains_base_out']}, не содержит: {agg['no_base_out']}",
        f"- древесная переплата delta_p = p_H(T_out) - q: "
        f"{dict(sorted(agg['delta_p'].items()))}",
        f"- aug(T_out) - gamma: "
        f"{dict(sorted(agg['aug_out_minus_gamma'].items()))}",
        f"- длина вращательного пути T_out->T_min: "
        f"{dict(sorted(agg['rotation_len'].items()))}",
        f"- одноячеечный обмен связывает стороны: "
        f"{agg['same_component']}, нет: {agg['diff_component']}",
        "",
        "## Частые промежуточные состояния поворотов (B, K, tagged_crit)",
        "",
    ]
    for k, c in agg["rotation_patterns"].most_common(12):
        lines.append(f"- {k}: {c}")
    lines += ["", "## Частые пары одноячеечных обменов ((удалена),(добавлена))", ""]
    for k, c in agg["exchange_pairs"].most_common(12):
        lines.append(f"- {k}: {c}")
    (OUT / f"dr_some_min_atlas{suffix}.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)
    print(f"\nвремя {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
