"""ZSide / DomIns / compatible residual — структурный атлас
(задание теоретика 2026-12-02).

Корпус: зональные (Delta=0) содержательные singleton-задачи драйверов
A/B/C из dr_search (те же, что в dr_zone_collapse).  Новых широких
переборов N>=8 нет.

Для каждого q-минимизатора: K, S, S-K, gamma, A=S-gamma, класс:
  side0 | side1_good (S-K=1, gamma=K) | side1_bad (S-K=1, gamma>K) |
  side_ge2.

DomIns: для каждой отсутствующей ячейки (x, x-1) проверяются условия
  строки x-1 и x "голые" (источники {0, diag});
  Q = L(x-2, 0);  Q >= 1 + max(b_x, b_{x-1});
после вставки независимый replay: новый выход строки x равен Q+1,
последнее дерево сохранено, Delta S, список понизившихся excess-строк,
флаг "заблокировано" (Delta S < 2).

Residual: для каждой вставки с Delta S >= 2 ищется tree-preserving
ремонт остатка <= K-1 ячеек (суперсеты M_T + c с последним деревом T и
задержкой H).  Для найденного: ячейки, полный размер, tagged-exactness
для b и b+ (TB), использует ли остаток вставленную ячейку как
companion (удаление c делает сеть невалидной), descending-совместимость
(в порядке убывания строк каждая ячейка попадает в строку с текущим
выходом > H).  Контрпример: Delta S >= 2, но остаток не ремонтируется
за <= K-1.

side_ge2: другой минимизатор с side <= 1, кратчайший вращательный путь
с метриками B, K, S, q, tagged-критичностью на каждом шаге.

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_zside_atlas.py
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import dr_core as dr
from dr_search import h_window, perturb, N, OUT
from dr_some_min_atlas import to_labeled, labeled_str, rotations, \
    tree_metrics

JSONL = OUT / "dr_zside_structural.jsonl"
REPORT = OUT / "dr_zside_report.md"
CERTS = OUT / "dr_zside_counterexamples.json"

_O = {}


def oracle_for(b):
    if b not in _O:
        _O[b] = dr.ProfileOracle(b)
    return _O[b]


def levels_of(rows, b):
    """Полные внутренние уровни L(x, y) для активных источников."""
    n = len(b)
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
    """Строка x голая: источники ровно {0, x}."""
    return row == ((1 << x) | 1)


def domins_candidates(rows, b):
    """Доминированные соседние вставки (x, x-1) по условиям задания."""
    n = len(b)
    lev = levels_of(rows, b)
    out = []
    for x in range(2, n):
        if (rows[x] >> (x - 1)) & 1:
            continue                       # ячейка уже есть
        if not bare(rows[x - 1], x - 1) or not bare(rows[x], x):
            continue
        Q = lev[x - 2][0]
        cond = Q >= 1 + max(b[x], b[x - 1])
        out.append({"x": x, "Q": Q,
                    "L_xm1_0": lev[x - 1][0], "L_x_0": lev[x][0],
                    "domination": cond})
    return out


def insert_and_measure(rows, b, H, x, proper_T, o):
    """Вставка (x, x-1): replay, сохранение дерева, падение S."""
    n = len(b)
    new = list(rows)
    new[x] |= 1 << (x - 1)
    new = tuple(new)
    cost, ot_new = dr.eval_int(new, b)
    _, ot_old = dr.eval_int(rows, b)
    S_old = sum(max(t - H, 0) for t in ot_old)
    S_new = sum(max(t - H, 0) for t in ot_new)
    dropped = [i for i in range(n) if ot_old[i] > H and ot_new[i] < ot_old[i]]
    # сохранение последнего дерева
    cells = frozenset((y, xx) for xx, r in enumerate(new)
                      for y in range(xx + 1) if (r >> y) & 1)
    tree_ok = dr.last_tree_mask(cells, n) == proper_T
    return {"rows": [hex(r) for r in new],
            "new_level_row_x": ot_new[x],
            "expected_Q_plus_1": None,      # заполняется снаружи
            "S_before": S_old, "S_after": S_new,
            "delta_S": S_old - S_new,
            "dropped_rows": dropped,
            "tree_preserved": tree_ok,
            "blocked": (S_old - S_new) < 2,
            "outputs_after": list(ot_new)}


def residual_repair(o, rows_after, c_bit, H, proper_T, B_T, K):
    """Минимальный tree-preserving ремонт сети rows_after (уже содержит
    вставленную ячейку c) с задержкой H.  Возвращает описание или None."""
    n = o.n
    mask_after = dr.rows_mask(tuple(rows_after), n)
    best = None
    best_rows = None
    delays = o.net_delays()
    for (cost, rows, cmask, ltm), d in zip(o.wd.nets, delays):
        if ltm != proper_T or (cmask & mask_after) != mask_after:
            continue
        if d != H:
            continue
        extra = cost - (B_T + 1)
        if best is None or extra < best:
            best = extra
            best_rows = rows
    if best is None:
        return None
    return {"residual_size": best, "rows": [hex(r) for r in best_rows],
            "within_budget": best <= K - 1}


def analyze_repair(o, rows_after, c_cell, rep, H, v):
    """Свойства найденного остатка: companion-использование c,
    descending-совместимость, tagged-exactness итоговой сети."""
    n = o.n
    b = o.b
    final = tuple(int(h, 16) for h in rep["rows"])
    c_bit_rows = list(final)
    # использует ли остаток ячейку c как companion:
    # удаление c из итоговой сети ломает валидность?
    wo = list(final)
    wo[c_cell[0]] &= ~(1 << c_cell[1])
    try:
        dr.eval_int(tuple(wo), b)
        uses_c = False
    except Exception:
        uses_c = True
    # остаточные ячейки (сверх rows_after)
    extra = [(x, y) for x in range(n) for y in range(x + 1)
             if ((final[x] >> y) & 1) and
             not ((rows_after[x] >> y) & 1)]
    # descending-совместимость: обрабатываем в порядке убывания строк,
    # каждая ячейка должна попадать в строку с текущим выходом > H
    cur = list(rows_after)
    desc_ok = True
    for x, y in sorted(extra, reverse=True):
        try:
            _, ot = dr.eval_int(tuple(cur), b)
        except Exception:
            desc_ok = False
            break
        if ot[x] <= H:
            desc_ok = False
        cur[x] |= 1 << y
    # tagged exactness итоговой сети для b и b+ (TB)
    bplus = tuple(bb + (1 if i == v else 0) for i, bb in enumerate(b))
    d_b = max(dr.eval_int(final, b)[1])
    d_bp = max(dr.eval_int(final, bplus)[1])
    total = sum(r.bit_count() - 1 for r in final)
    return {"extra_cells": [list(c) for c in extra],
            "uses_inserted_as_companion": uses_c,
            "descending_compatible": desc_ok,
            "D_b": d_b, "D_bplus": d_bp,
            "tagged_exact": d_b <= H and d_bp == H + 1,
            "total_size": total}


def rotation_certificate(o, m_from, mins, H, v, q):
    """Путь от минимизатора side>=2 к ближайшему side<=1."""
    targets = [m for m in mins if m["S"] - m["K"] <= 1]
    if not targets:
        return None
    b = o.b
    n = o.n
    t_from = to_labeled(dr.gen_trees(0, n - 1)[0], 0, 0)  # placeholder
    # восстановим деревья по depths
    by_depths = {tuple(tr[1]): tr[0] for tr in o.wd.trees}
    src = to_labeled(by_depths[tuple(m_from["depths"])], 0, n - 1)
    best = None
    for m in targets:
        dst = to_labeled(by_depths[tuple(m["depths"])], 0, n - 1)
        path = _rotation_path_metrics(src, dst, b, H, v)
        if path is not None and (best is None or len(path) < len(best[0])):
            best = (path, m)
    if best is None:
        return None
    path, m = best
    return {"target_depths": m["depths"], "target_side": m["S"] - m["K"],
            "length": len(path) - 1,
            "steps": [{"depths": s["depths"], "B": s["B"], "K": s["K"],
                       "p_H": s["p_H"], "tagged_crit": s["tagged_crit"],
                       "q_admissible": s["q_admissible"]}
                      for s in path]}


def _rotation_path_metrics(t_from, t_to, b, H, v):
    from collections import deque
    start, goal = labeled_str(t_from), labeled_str(t_to)
    if start == goal:
        return [tree_metrics(t_from, b, H, v)]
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


def process_profile(job):
    b, hv = job
    b = tuple(b)
    o = oracle_for(b)
    recs = []
    for H, v in sorted(set(hv)):
        C = dr.arrival_snir_C(b, H)
        if C < o.n - 1 or o.Delta(H) != 0:
            continue                       # только зона
        outs = o.tree_outputs()
        cand = []
        for (t, depths, rows, cmask, B, proper), ot in zip(o.wd.trees,
                                                           outs):
            if ot[-1] != H or b[v] + depths[v] != H:
                continue
            E = max(ot)
            K = E - H
            S = sum(max(x - H, 0) for x in ot)
            cand.append((B + K, t, depths, rows, cmask, proper, B, K,
                         S, ot))
        if not cand:
            continue
        q = min(c[0] for c in cand)
        mins_raw = [c for c in cand if c[0] == q]
        if not any(c[8] > c[7] for c in mins_raw):
            continue
        mins = []
        for p, t, depths, rows, cmask, proper, B, K, S, ot in mins_raw:
            g, repairs = o.gamma_and_repairs(cmask, H, proper)
            side = S - K
            cls = ("side0" if side == 0 else
                   "side1_good" if side == 1 and g == K else
                   "side1_bad" if side == 1 else "side_ge2")
            mins.append({"tree": dr.tree_str(t, 0, o.n - 1),
                         "depths": list(depths),
                         "rows": [hex(r) for r in rows],
                         "outputs": list(ot),
                         "B": B, "K": K, "S": S, "gamma": g,
                         "A": (S - g) if g is not None else None,
                         "side": side, "class": cls,
                         "_rows": rows, "_proper": proper})
        rec = {"b": list(b), "H": H, "v": v, "q": q,
               "minimizers": [], "dominated_candidates": [],
               "residual_repairs": [], "rotation_certificates": []}
        for m in mins:
            rec["minimizers"].append(
                {k: v2 for k, v2 in m.items() if not k.startswith("_")})
            rows = m["_rows"]
            for cand_d in domins_candidates(rows, b):
                x = cand_d["x"]
                meas = insert_and_measure(rows, b, H, x, m["_proper"], o)
                meas["expected_Q_plus_1"] = cand_d["Q"] + 1
                meas["level_matches"] = (
                    meas["new_level_row_x"] == cand_d["Q"] + 1)
                cand_d = dict(cand_d)
                cand_d["tree"] = m["tree"]
                cand_d["measure"] = meas
                rec["dominated_candidates"].append(cand_d)
                if cand_d["domination"] and meas["delta_S"] >= 2 \
                        and meas["tree_preserved"]:
                    rows_after = tuple(int(h, 16) for h in meas["rows"])
                    rep = residual_repair(o, rows_after,
                                          (x, x - 1), H, m["_proper"],
                                          m["B"], m["K"])
                    if rep is not None:
                        det = analyze_repair(o, rows_after, (x, x - 1),
                                             rep, H, v)
                        rep.update(det)
                        rep["tree"] = m["tree"]
                        rep["inserted"] = [x, x - 1]
                        rep["K"] = m["K"]
                        rep["ok"] = rep["within_budget"] and \
                            rep["tagged_exact"]
                        rec["residual_repairs"].append(rep)
                    else:
                        rec["residual_repairs"].append(
                            {"tree": m["tree"], "inserted": [x, x - 1],
                             "residual_size": None, "ok": False,
                             "counterexample": True,
                             "K": m["K"]})
        for m in mins:
            if m["side"] >= 2:
                rc = rotation_certificate(o, m, mins, H, v, q)
                if rc:
                    rec["rotation_certificates"].append(
                        {"from_depths": m["depths"], **rc})
        recs.append(rec)
    return recs


def corpus_tasks():
    by_b = defaultdict(list)
    seen = set()

    def add(b, Hs):
        b = tuple(b)
        for H in Hs:
            if (b, H) not in seen:
                seen.add((b, H))
                for v in range(len(b)):
                    by_b[b].append((H, v))

    for b in product((0, 1, 2), repeat=N):
        add(b, h_window(b))
    seeds = [((0, h, h) + (0,) * (N - 3), h + 2) for h in range(1, 11)]
    seeds += [((1, 1, 1, 1, 3, 6), 9), ((0, 2, 2, 0, 0, 0), 4),
              ((0, 1, 8, 4, 7, 1, 7, 5), 12)]
    for b, H0 in seeds:
        add(b, h_window(b))
        for bb in perturb(b):
            add(bb, [H for H in (H0 - 1, H0, H0 + 1)
                     if dr.arrival_snir_C(bb, H) >= N - 1])
    for h in range(1, 9):
        for bb in ((0, h, h, h) + (0,) * (N - 4),
                   (0, h, h) + (0,) * (N - 4) + (1,),
                   (0, h, h) + (0,) * (N - 4) + (2,),
                   (0, h, h + 1) + (0,) * (N - 3),
                   (0, h, h - 1) + (0,) * (N - 3)):
            add(bb, h_window(bb))
    return sorted(by_b.items())


def main():
    t0 = time.time()
    jobs = corpus_tasks()
    print(f"профилей: {len(jobs)}", flush=True)
    stats = Counter()
    contra = []
    fh = open(JSONL, "w")
    done = 0
    with mp.Pool(5) as pool:
        for recs in pool.imap_unordered(process_profile, jobs,
                                        chunksize=4):
            for r in recs:
                fh.write(json.dumps(r) + "\n")
                stats["tasks"] += 1
                for m in r["minimizers"]:
                    stats[m["class"]] += 1
                for c in r["dominated_candidates"]:
                    if c["domination"]:
                        stats["dominated"] += 1
                        if c["measure"]["delta_S"] >= 2:
                            stats["drop_ge2"] += 1
                for rep in r["residual_repairs"]:
                    if rep.get("counterexample"):
                        stats["counterexamples_norepair"] += 1
                        contra.append(r)
                    elif rep["ok"]:
                        stats["residual_ok"] += 1
                        if rep["uses_inserted_as_companion"]:
                            stats["residual_uses_companion"] += 1
                        if rep["descending_compatible"]:
                            stats["residual_descending"] += 1
                    else:
                        stats["residual_over_budget"] += 1
                # спасение минимизатора: существует ли dominated-вставка
                # с падением >=2 и остатком в бюджете K-1
                rescued = set()
                for rep in r["residual_repairs"]:
                    if rep.get("ok"):
                        rescued.add(rep["tree"])
                for m in r["minimizers"]:
                    if m["class"] == "side1_bad":
                        stats["bad_rescued" if m["tree"] in rescued
                              else "bad_not_rescued"] += 1
            done += 1
            if done % 200 == 0:
                fh.flush()
                print(f"{done}/{len(jobs)}, {time.time()-t0:.0f}s",
                      flush=True)
    fh.close()
    CERTS.write_text(json.dumps(contra, indent=1))
    lines = ["# ZSide / DomIns / compatible residual — атлас", ""]
    for k in ("tasks", "side0", "side1_good", "side1_bad", "side_ge2",
              "dominated", "drop_ge2", "residual_ok",
              "residual_uses_companion", "residual_descending",
              "counterexamples_norepair", "residual_over_budget", "bad_rescued", "bad_not_rescued"):
        lines.append(f"- {k}: {stats[k]}")
    lines.append(f"- время: {time.time()-t0:.0f}s")
    REPORT.write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
