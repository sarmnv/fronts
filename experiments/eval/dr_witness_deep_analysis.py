"""Глубокий анализ сохранённых свидетелей db/exact на N=5..24.

По сохранённым witness-сетям (без новых переборов сетей/деревьев):
  - replay: стоимость, задержка, для вещественных точек — округление
    (b, chi, H) и tagged-проверка D(M,b)<=H, D(M,b+)==H+1;
  - последнее дерево T(M): B_T, k=size-B_T, D_T, E_T, K, R (префиксные
    глубины), tight/untight, delta, Phi;
  - locked-форма (InitialCombBarrier + path-comb) по каждому
    tagged-критическому листу v; для locked — прямой подъём U и
    promotion длины 1/2 (acceptance: tagged tight W, p_H(W)<=pi_T);
  - unit-order собственного augmentation X = M \\ M_T: топологический
    порядок (+ все перестановки при k<=4), пошаговые Delta_local /
    Delta_global, multidrop, глобальные скачки.

Run: .venv/bin/python -u experiments/eval/dr_witness_deep_analysis.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from fractions import Fraction
from itertools import permutations
from pathlib import Path

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")

import dr_core as dr
from fronts.cellmap.model import check_validity, evaluate_rows
from dr_some_min_atlas import labeled_str, labeled_depths
from dr_rotutil import rotations_pos
from dr_locked_shared_scan import (TreeRec, e_prefix, tree_metrics,
                                   locked_info, direct_lift)
from dr_promotion_unitorder import tree_from_rows

ROOT = Path("/home/work/DSE/fronts")
OUT = ROOT / "experiments/eval/intermediate_pilot"


# ------------------------------------------------------------- helpers

def rec_of(t, n, cache):
    s = labeled_str(t)
    if s not in cache:
        cache[s] = TreeRec(t, n)
    return cache[s]


def w_met(t, b, H, e, cache):
    n = len(b)
    rec = rec_of(t, n, cache)
    o = dr.eval_int(rec.rows, b)[1]
    m = tree_metrics(rec, o, e, H)
    d = labeled_depths(t)
    return rec, {"outputs": list(o), "D": o[-1], "E": m["E"], "K": m["K"],
                 "R": m["R"], "pi": m["pi"], "p_H": m["p_H"],
                 "tight": m["tight"], "B": rec.B,
                 "depths": [d[i] for i in range(n)]}


def promotion(b, H, v, t_T, t_U, mT, e, cache):
    """1-шаг/2-шаг promotion из U; acceptance p_H(W)<=pi_T, tagged v."""
    one, two = [], []
    for W, pos, drc, span in rotations_pos(t_U):
        rec, mW = w_met(W, b, H, e, cache)
        if not (mW["D"] == H and b[v] + mW["depths"][v] == H
                and mW["tight"]):
            continue
        acc = (drc == "L")
        one.append({"pos": list(pos), "dir": drc,
                    "contains0": bool(span[0] == 0), "W": mW,
                    "left": acc, "p_le_piT": bool(mW["p_H"] <= mT["pi"])})
    good = [x for x in one if x["p_le_piT"]]
    if good:
        return {"one_step": len(good), "witness": good[0]}
    seen = set()
    for V, pos1, drc1, span1 in rotations_pos(t_U):
        sV = labeled_str(V)
        if sV in seen:
            continue
        seen.add(sV)
        _, mV = w_met(V, b, H, e, cache)
        for W, pos2, drc2, span2 in rotations_pos(V):
            rec, mW = w_met(W, b, H, e, cache)
            if not (mW["D"] == H and b[v] + mW["depths"][v] == H
                    and mW["tight"] and mW["p_H"] <= mT["pi"]):
                continue
            two.append({"V": {"tree": sV, "is_T": bool(sV == labeled_str(t_T)),
                              "dir": drc1, "K": mV["K"], "R": mV["R"],
                              "tagged": bool(b[v] + mV["depths"][v] == H)},
                        "W": {"pos": list(pos2), "dir": drc2,
                              "contains0": bool(span2[0] == 0), **mW}})
    if two:
        via_T = [x for x in two if x["V"]["is_T"] and x["W"]["dir"] == "L"
                 and not x["W"]["contains0"]]
        return {"one_step": 0, "two_step": len(two),
                "two_via_T_left": len(via_T), "witness": (via_T or two)[0]}
    return {"one_step": 0, "two_step": 0}


def unit_order(b, base_rows, proper_T, X, n, full_perm):
    """Пошаговый профиль augmentation X над базой base_rows."""
    base_rows = tuple(base_rows)
    _, o0 = dr.eval_int(base_rows, b)

    def run(order):
        rows = list(base_rows)
        steps = []
        for (x, y) in order:
            prev = list(rows)
            _, o_prev = dr.eval_int(tuple(rows), b)
            rows[x] |= 1 << y
            cur = tuple(rows)
            ok, _ = check_validity(cur, n)
            if not ok:
                return None
            cells = frozenset((u, v) for v, r in enumerate(cur)
                              for u in range(v + 1) if (r >> u) & 1)
            if dr.last_tree_mask(cells, n) != proper_T:
                return None
            _, o_cur = dr.eval_int(cur, b)
            steps.append({"cell": [x, y], "outputs": list(o_cur),
                          "E": max(o_cur),
                          "d_local": o_cur[x] - o_prev[x],
                          "d_global": max(o_cur) - max(o_prev)})
        return steps

    orders = []
    perms = permutations(X) if (full_perm and len(X) <= 4) else [tuple(X)]
    for perm in perms:
        st = run(list(perm))
        if st is not None:
            orders.append({"order": [list(c) for c in perm], "steps": st,
                           "unit": all(s["d_global"] == -1 for s in st)})
    return {"E0": max(o0), "k": len(X), "n_orders": len(orders),
            "unit_exists": any(o["unit"] for o in orders),
            "orders": orders,
            "multidrop": [s for o in orders for s in o["steps"]
                          if s["d_local"] < -1],
            "global_jump": [s for o in orders for s in o["steps"]
                            if abs(s["d_global"]) > 1]}


# ------------------------------------------------------------- main

def main():
    t0 = time.time()
    cache = {}
    records = []
    stats = Counter()
    per_n = Counter()
    for path in sorted(ROOT.glob("db/exact/n*/*.json")):
        j = json.loads(path.read_text())
        a = [Fraction(x) for x in j["profile"]]
        n = len(a)
        int_prof = j["integer_profile"]
        for p in j["points"]:
            w = p.get("witness")
            if not w or p.get("size") is None:
                continue
            rows = tuple(int(r) for r in w)
            D = Fraction(p["D"])
            size = p["size"]
            # replay под исходным профилем
            cost, outs, _ = evaluate_rows(rows, a)
            replay_ok = bool(cost == size and max(outs) <= D)
            # округление
            if int_prof and D.denominator == 1:
                H = int(D)
                b = tuple(int(x) for x in a)
                chi = []
                rounded = False
            else:
                H = math.floor(D)
                b = tuple(math.ceil(a[v] - D) + H for v in range(n))
                chi = [v for v in range(n)
                       if (D - a[v]).denominator == 1]
                rounded = True
            e = e_prefix(b)
            f = 2 * n - 2 + dr.e_min(b)
            C = f - H
            r_def = size - C
            # tagged-проверка округлённой задачи
            _, o_b = dr.eval_int(rows, b)
            bplus = tuple(b[v] + (1 if v in chi else 0) for v in range(n))
            _, o_bp = dr.eval_int(rows, bplus)
            tagged_ok = bool(max(o_b) <= H and max(o_bp) == H + 1) \
                if rounded else None
            # последнее дерево
            cells_M = frozenset((y, x) for x, rr in enumerate(rows)
                                for y in range(x + 1) if (rr >> y) & 1)
            proper = dr.last_tree_mask(cells_M, n)
            t_T = tree_from_rows(rows, n)
            rec_T = rec_of(t_T, n, cache)
            B_T = rec_T.B
            k_aug = size - B_T
            o_T = dr.eval_int(rec_T.rows, b)[1]
            D_T = o_T[-1]
            # метрики дерева при H (если D_T == H) иначе при D_T
            Ht = H if D_T == H else D_T
            mT = tree_metrics(rec_T, o_T, e, Ht)
            delta = B_T - (f - Ht)
            # tagged-критические листья
            crit = [v for v in range(n) if b[v] + rec_T.depths[v] == Ht]
            vcand = [v for v in chi if v in crit] if chi else crit
            rec = {"file": path.name, "n": n, "D": str(D), "size": size,
                   "source": p.get("source"), "rounded": rounded,
                   "H": H, "C": C, "r": r_def, "replay_ok": replay_ok,
                   "tagged_ok": tagged_ok,
                   "delay_under_b": max(o_b), "D_T": D_T,
                   "tree": rec_T.s, "B_T": B_T, "k_aug": k_aug,
                   "E_T": mT["E"], "K": mT["K"], "R": mT["R"],
                   "tight": mT["tight"], "delta": delta,
                   "Phi": mT["K"] - mT["R"], "pi": mT["pi"],
                   "p_H": mT["p_H"], "chi": chi, "crit": crit,
                   "rows": [hex(x) for x in rows],
                   "K_le_k": bool(mT["K"] <= k_aug),
                   "R_le_k": bool(mT["R"] <= k_aug)}
            stats["witnesses"] += 1
            per_n[n] += 1
            if not replay_ok:
                stats["REPLAY_FAIL"] += 1
            if rounded and not tagged_ok:
                stats["TAGGED_FAIL"] += 1
            if D_T != H:
                stats["D_T_ne_H"] += 1
            if not mT["tight"]:
                stats["untight"] += 1
            if mT["K"] > k_aug:
                stats["K_gt_k"] += 1
            # locked / promotion
            locks = []
            for v in vcand:
                li = locked_info(t_T, v, n)
                if li and li["locked"]:
                    locks.append((v, li))
            rec["locked_vs"] = [v for v, _ in locks]
            if locks:
                stats["locked"] += 1
                v, li = locks[0]
                t_U = direct_lift(t_T, li["parent_path"])
                _, mU = w_met(t_U, b, Ht, e, cache)
                rec["promotion"] = promotion(b, Ht, v, t_T, t_U,
                                             {"pi": mT["pi"]}, e, cache)
                pr = rec["promotion"]
                if pr.get("one_step"):
                    stats["promo_1"] += 1
                elif pr.get("two_step"):
                    stats["promo_2"] += 1
                else:
                    stats["promo_none"] += 1
            # unit-order собственного augmentation
            X = []
            base_rows = rec_T.rows
            for x in range(n):
                diff = rows[x] & ~base_rows[x]
                for y in range(x + 1):
                    if (diff >> y) & 1:
                        X.append((x, y))
            if X:
                # топологический порядок: строка по возрастанию,
                # source по убыванию (как в §7.2)
                X = sorted(X, key=lambda c: (c[0], -c[1]))
                uo = unit_order(b, base_rows, proper, X, n,
                                full_perm=True)
                rec["unit_order"] = {"k": uo["k"],
                                     "n_orders": uo["n_orders"],
                                     "unit_exists": uo["unit_exists"],
                                     "n_multidrop": len(uo["multidrop"]),
                                     "n_global_jump": len(uo["global_jump"])}
                stats["with_aug"] += 1
                if uo["unit_exists"]:
                    stats["unit_ok"] += 1
                else:
                    stats["UNIT_FAIL"] += 1
                if uo["multidrop"]:
                    stats["multidrop"] += 1
                if uo["global_jump"]:
                    stats["GLOBAL_JUMP"] += 1
            records.append(rec)
    with (OUT / "dr_witness_deep.jsonl").open("w") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    print(f"per N: {dict(sorted(per_n.items()))}")
    print(f"stats: {dict(stats)}")
    print(f"elapsed {time.time() - t0:.0f}s; records -> dr_witness_deep.jsonl")


if __name__ == "__main__":
    main()
