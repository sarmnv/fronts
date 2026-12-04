"""Задание (12) §7: LockedTightPromotion (лемма 48) и RepairUnitOrder.

§7.1: для 705 активных zonal locked untight (T,U) из 6.1
(dr_locked_rho_raw.jsonl): профиль (alpha,beta), все одновращательные
образы U, acceptance леммы 48 (beta=0: любое tagged tight вращение;
beta=1: tagged tight left), следствие p_H(W)<=pi_T; при отсутствии —
обход длины два без монотонности. Обязательные регрессии: активный
пример b=(-1,-2,-1,0,0,0,-2) (нет 1-шага, есть 2-шаг через V=T) и
незональный b=(0,0,0,1,0,0) (pi_T=8<q_v=9, нет zero-defect).

§7.2: все exact 2-repairs из 6.2 (dr_shared_cut.jsonl): топологический
порядок (строка по возрастанию, source по убыванию), все допустимые
порядки, пошаговые rows/outputs, Delta_local/Delta_global, поиск
глобального unit-order. Multidrop regression b=(-1,-1,-1,0,-1,-1).

Run: .venv/bin/python -u experiments/eval/dr_promotion_unitorder.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from itertools import permutations
from pathlib import Path

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")

import dr_core as dr
from dr_some_min_atlas import labeled_str, labeled_depths
from dr_rotutil import rotations_pos
from dr_locked_shared_scan import TreeRec, trees_of, e_prefix, tree_metrics, \
    last_tree_upto

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")


# ------------------------------------------------------- tree <-> rows

def tree_from_rows(rows, n):
    """Labeled дерево — последнее дерево сети rows."""
    cells = frozenset((y, x) for x, r in enumerate(rows)
                      for y in range(x + 1) if (r >> y) & 1)

    def build(lo, hi):
        if lo == hi:
            return lo
        srcs = sorted(u for (u, v) in cells if v == hi and u >= lo)
        assert srcs and srcs[0] == lo and srcs[-1] == hi, (lo, hi, srcs)
        z = srcs[1]
        return (build(lo, z - 1), build(z, hi))

    return build(0, n - 1)


def rec_of(t, n, cache):
    s = labeled_str(t)
    if s not in cache:
        cache[s] = TreeRec(t, n)
    return cache[s]


def w_metrics(t, b, H, v, e, cache):
    """Полные метрики дерева t для (b,H,v)."""
    n = len(b)
    rec = rec_of(t, n, cache)
    o = dr.eval_int(rec.rows, b)[1]
    m = tree_metrics(rec, o, e, H)
    d = labeled_depths(t)
    return {"tree": rec.s, "rows": [hex(r) for r in rec.rows],
            "outputs": list(o), "depths": [d[i] for i in range(n)],
            "B": rec.B, "D": o[-1], "E": m["E"], "K": m["K"], "R": m["R"],
            "pi": m["pi"], "p_H": m["p_H"], "tight": m["tight"],
            "tagged": bool(o[-1] == H and b[v] + d[v] == H)}


# ------------------------------------------------------- §7.1

def promotion_analysis(b, H, v, C, q_v, t_T, t_U, e, cache, n):
    """Анализ одной пары (T,U).  Возвращает запись."""
    mT = w_metrics(t_T, b, H, v, e, cache)
    mU = w_metrics(t_U, b, H, v, e, cache)
    rec = {"b": list(b), "H": H, "v": v, "C": C, "q_v": q_v,
           "T": mT, "U": mU,
           "underbudget": bool(mT["pi"] < q_v)}
    alpha = mT["K"] - mU["K"]
    beta = mU["R"] - mT["R"]
    rec["alpha"], rec["beta"] = alpha, beta
    rec["profile_ok"] = bool((alpha, beta) in ((0, 1), (1, 0), (1, 1)))
    rec["U_tight"] = mU["tight"]
    rec["D_U_is_H"] = bool(mU["D"] == H)
    if not (mU["tight"] and mU["D"] == H):
        rec["lemma48_applicable"] = False
        return rec
    rec["lemma48_applicable"] = True
    # одновращательные образы
    one = []
    for W, pos, drc, span in rotations_pos(t_U):
        mW = w_metrics(W, b, H, v, e, cache)
        if not (mW["tagged"] and mW["tight"]):
            continue
        acc = (beta == 0) or (beta == 1 and drc == "L")
        one.append({"pos": list(pos), "dir": drc, "span": list(span),
                    "contains0": bool(span[0] == 0), "W": mW,
                    "lemma48_acc": bool(acc),
                    "p_le_piT": bool(mW["p_H"] <= mT["pi"])})
    rec["n_rot_U"] = len(rotations_pos(t_U))
    rec["one_step_tagged_tight"] = one
    good1 = [x for x in one if x["lemma48_acc"] and x["p_le_piT"]]
    rec["one_step_promotion"] = len(good1)
    if good1:
        rec["witness1"] = good1[0]
        return rec
    # обход длины два, без монотонности
    two = []
    seen = set()
    for V, pos1, drc1, span1 in rotations_pos(t_U):
        sV = labeled_str(V)
        if sV in seen:
            continue
        seen.add(sV)
        mV = w_metrics(V, b, H, v, e, cache)
        for W, pos2, drc2, span2 in rotations_pos(V):
            mW = w_metrics(W, b, H, v, e, cache)
            if not (mW["tagged"] and mW["tight"]):
                continue
            if mW["p_H"] > mT["pi"]:
                continue
            two.append({"V": {"pos": list(pos1), "dir": drc1,
                              "span": list(span1), "tree": mV["tree"],
                              "rows": mV["rows"], "outputs": mV["outputs"],
                              "K": mV["K"], "R": mV["R"], "pi": mV["pi"],
                              "p_H": mV["p_H"], "D": mV["D"],
                              "tagged": mV["tagged"],
                              "is_T": bool(sV == mT["tree"])},
                        "W": {"pos": list(pos2), "dir": drc2,
                              "span": list(span2), "contains0":
                              bool(span2[0] == 0), **mW}})
    rec["two_step_promotion"] = len(two)
    if two:
        via_T = [x for x in two if x["V"]["is_T"]
                 and x["W"]["dir"] == "L" and not x["W"]["contains0"]
                 and x["W"]["K"] == rec["T"]["K"] - 1
                 and x["W"]["R"] == rec["T"]["R"]]
        rec["two_via_T_leftK"] = len(via_T)
        rec["witness2"] = (via_T or two)[0]
    return rec


def selftest_promotion():
    cache = {}
    # активный regression: нет 1-шага, есть 2-шаг через V=T
    b = (-1, -2, -1, 0, 0, 0, -2)
    n, H, v, q_v, C = 7, 3, 2, 9, 8
    e = e_prefix(b)
    rows_U = (1, 3, 5, 9, 17, 33, 113)
    rows_T = (1, 3, 7, 9, 17, 33, 113)
    rows_W = (1, 3, 7, 9, 17, 49, 81)
    t_U = tree_from_rows(rows_U, n)
    t_T = tree_from_rows(rows_T, n)
    assert labeled_str(t_T) == labeled_str((((0, (1, 2)), 3), (4, (5, 6))))
    rec = promotion_analysis(b, H, v, C, q_v, t_T, t_U, e, cache, n)
    assert (rec["alpha"], rec["beta"]) == (0, 1), rec
    assert rec["T"]["p_H"] == 10 and rec["T"]["pi"] == 9
    assert rec["U"]["p_H"] == 9 and rec["U"]["pi"] == 9
    assert rec["U_tight"] and rec["D_U_is_H"]
    assert rec["one_step_promotion"] == 0, rec["one_step_tagged_tight"]
    assert rec["two_step_promotion"] >= 1
    w2 = rec["witness2"]
    assert w2["V"]["is_T"] and w2["W"]["dir"] == "L" \
        and not w2["W"]["contains0"]
    assert w2["W"]["rows"] == [hex(r) for r in rows_W]
    assert not rec["underbudget"]
    # незональный regression
    b2 = (0, 0, 0, 1, 0, 0)
    n2, H2, v2 = 6, 3, 2
    e2 = e_prefix(b2)
    t_T2 = tree_from_rows((1, 3, 7, 9, 17, 57), n2)
    t_U2 = tree_from_rows((1, 3, 5, 9, 17, 57), n2)
    rec2 = promotion_analysis(b2, H2, v2, 7, 9, t_T2, t_U2, e2, cache, n2)
    assert rec2["T"]["pi"] == 8 and rec2["underbudget"]
    # зональности нет: zero-defect дерева (B=7,E=3) не существует
    assert not any(r.B == 7 and max(dr.eval_int(r.rows, b2)[1]) == 3
                   for r in trees_of(6))
    print("promotion selftest OK")


# ------------------------------------------------------- §7.2

_NET_MASKS: dict[int, set] = {}


def net_masks(n):
    if n not in _NET_MASKS:
        wd = dr.width_data(n)
        _NET_MASKS[n] = set(cmask for _, _, cmask, _ in wd.nets)
    return _NET_MASKS[n]


def unit_order_analysis(b, H, base_rows, proper_T, X, n):
    """X — список (row, source).  Все допустимые порядки, пошаговый
    профиль.  Возвращает (запись, флаг глобального контрпримера)."""
    base_rows = tuple(base_rows)
    masks = net_masks(n)
    _, o0 = dr.eval_int(base_rows, b)
    E0 = max(o0)
    base_mask = dr.rows_mask(base_rows, n)

    def run_order(order):
        rows = list(base_rows)
        steps = []
        for (x, y) in order:
            prev_rows = tuple(rows)
            _, o_prev = dr.eval_int(prev_rows, b)
            rows[x] |= 1 << y
            cur = tuple(rows)
            cm = dr.rows_mask(cur, n)
            valid = cm in masks
            if not valid:
                return None
            cells = frozenset((u, v) for v, r in enumerate(cur)
                              for u in range(v + 1) if (r >> u) & 1)
            tree_ok = dr.last_tree_mask(cells, n) == proper_T
            if not tree_ok:
                return None
            _, o_cur = dr.eval_int(cur, b)
            steps.append({"cell": [x, y], "valid": True,
                          "tree_preserved": True,
                          "rows": [hex(r) for r in cur],
                          "outputs": list(o_cur),
                          "E": max(o_cur), "last": o_cur[-1],
                          "d_local": o_cur[x] - o_prev[x],
                          "d_global": max(o_cur) - max(o_prev),
                          "max_holders": [i for i in range(n)
                                          if o_cur[i] == max(o_cur)]})
        return steps

    orders = []
    for perm in permutations(X):
        steps = run_order(list(perm))
        if steps is not None:
            orders.append({"order": [list(c) for c in perm],
                           "steps": steps,
                           "unit_global": bool(all(
                               s["d_global"] == -1 for s in steps))})
    rec = {"E0": E0, "K": len(X), "n_admissible_orders": len(orders),
           "orders": orders}
    rec["unit_order_exists"] = any(o["unit_global"] for o in orders)
    # локальные multidrop-шаги по всем допустимым порядкам
    multi = []
    for o in orders:
        for s in o["steps"]:
            if s["d_local"] < -1:
                multi.append({"order": o["order"], "cell": s["cell"],
                              "d_local": s["d_local"],
                              "d_global": s["d_global"],
                              "max_holders": s["max_holders"],
                              "outputs": s["outputs"]})
    rec["multidrop_steps"] = multi
    # контрпример: валидная tree-preserving вставка с |d_global| > 1
    rec["global_jump_fail"] = any(
        abs(s["d_global"]) > 1 for o in orders for s in o["steps"])
    return rec


def selftest_unitorder():
    # multidrop regression: b=(-1,-1,-1,0,-1,-1), (1,3,5,15,17,51)
    # + (4,3) -> (1,3,5,15,25,51)
    b = (-1, -1, -1, 0, -1, -1)
    n = 6
    rows = (1, 3, 5, 15, 17, 51)
    _, o = dr.eval_int(rows, b)
    assert list(o) == [-1, 0, 1, 3, 4, 4], o
    new = list(rows)
    new[4] |= 1 << 3
    _, o2 = dr.eval_int(tuple(new), b)
    assert list(o2) == [-1, 0, 1, 3, 2, 4], o2
    assert tuple(new) == (1, 3, 5, 15, 25, 51)
    cells = frozenset((y, x) for x, r in enumerate(new)
                      for y in range(x + 1) if (r >> y) & 1)
    base_cells = frozenset((y, x) for x, r in enumerate(rows)
                           for y in range(x + 1) if (r >> y) & 1)
    assert dr.last_tree_mask(cells, n) == dr.last_tree_mask(base_cells, n)
    # валидность вставки: companion диагонален (следующий источник 4)
    masks = net_masks(n)
    assert dr.rows_mask(tuple(new), n) in masks
    rec = unit_order_analysis(b, 4, rows,
                              dr.last_tree_mask(base_cells, n),
                              [(4, 3)], n)
    st = rec["orders"][0]["steps"][0]
    assert st["d_local"] == -2 and st["d_global"] == 0, st
    assert rec["multidrop_steps"] and not rec["global_jump_fail"]
    print("unitorder selftest OK")


# ------------------------------------------------------- main

def main():
    t0 = time.time()
    selftest_promotion()
    selftest_unitorder()

    # ---------------- §7.1 ----------------
    locked = [json.loads(l) for l in open(OUT / "dr_locked_rho_raw.jsonl")]
    n = 7
    cache = {}
    promo_records = []
    stats = Counter()
    for r in locked:
        b = tuple(r["b"])
        H, v, C, q_v = r["H"], r["v"], r["C"], r["q_v"]
        e = e_prefix(b)
        rows_T = tuple(int(h, 16) for h in r["T"]["rows"])
        rows_U = tuple(int(h, 16) for h in r["U"]["rows"])
        t_T = tree_from_rows(rows_T, n)
        t_U = tree_from_rows(rows_U, n)
        rec = promotion_analysis(b, H, v, C, q_v, t_T, t_U, e, cache, n)
        # сверка с сохранёнными метриками 6.1
        assert rec["T"]["B"] == r["T"]["B"] and rec["T"]["K"] == r["T"]["K"]
        assert rec["T"]["R"] == r["T"]["R"] and rec["U"]["B"] == r["U"]["B"]
        promo_records.append(rec)
        stats["total"] += 1
        stats[f"ab_{rec['alpha']}{rec['beta']}"] += 1
        if rec["underbudget"]:
            stats["UNDERBUDGET_FAIL"] += 1
        if not rec.get("lemma48_applicable"):
            stats["not_applicable"] += 1
            continue
        if rec["one_step_promotion"]:
            stats["one_step"] += 1
        elif rec.get("two_step_promotion"):
            stats["two_step"] += 1
            if rec.get("two_via_T_leftK"):
                stats["two_via_T_leftK"] += 1
        else:
            stats["no_promotion"] += 1
    with (OUT / "dr_locked_tight_promotion.jsonl").open("w") as fh:
        for rec in promo_records:
            fh.write(json.dumps(rec) + "\n")
    print(f"[7.1] {dict(stats)}", flush=True)
    no_promo = [r for r in promo_records
                if r.get("lemma48_applicable")
                and not r["one_step_promotion"]
                and not r.get("two_step_promotion")]
    print(f"[7.1] записей без promotion длины <=2: {len(no_promo)}",
          flush=True)

    # ---------------- §7.2 ----------------
    cuts = [json.loads(l) for l in open(OUT / "dr_shared_cut.jsonl")]
    uo_records = []
    ustats = Counter()
    dist = Counter()
    for r in cuts:
        an = r["analysis"]
        if an.get("no_K_repair"):
            ustats["skipped_no_repair"] += 1
            continue
        b = tuple(r["b"])
        H = r["H"]
        base_rows = tuple(int(h, 16) for h in r["rows"])
        cells = frozenset((y, x) for x, rr in enumerate(base_rows)
                          for y in range(x + 1) if (rr >> y) & 1)
        proper_T = dr.last_tree_mask(cells, 7)
        for f in an["repairs"]:
            X = [tuple(c) for c in f["X"]]
            # топологический порядок: строка по возрастанию, source по убыванию
            topo = sorted(X, key=lambda c: (c[0], -c[1]))
            rec = unit_order_analysis(b, H, base_rows, proper_T, X, 7)
            rec.update({"b": list(b), "H": H, "v": r["v"],
                        "tree": r["tree"], "X": [list(c) for c in X],
                        "topo_order": [list(c) for c in topo]})
            uo_records.append(rec)
            ustats["repairs"] += 1
            if rec["global_jump_fail"]:
                ustats["GLOBAL_JUMP_FAIL"] += 1
            if rec["unit_order_exists"]:
                ustats["unit_order"] += 1
            else:
                ustats["NO_UNIT_ORDER_FAIL"] += 1
            if rec["multidrop_steps"]:
                ustats["with_multidrop"] += 1
            for o in rec["orders"]:
                if o["order"] == [list(c) for c in topo]:
                    for s in o["steps"]:
                        dist[(rec["K"], s["d_local"], s["d_global"])] += 1
    with (OUT / "dr_repair_unit_order.jsonl").open("w") as fh:
        for rec in uo_records:
            fh.write(json.dumps(rec) + "\n")
    print(f"[7.2] {dict(ustats)}", flush=True)
    print(f"[7.2] (K, d_local, d_global) по топологическому порядку: "
          f"{dict(sorted(dist.items()))}", flush=True)
    print(f"elapsed {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
