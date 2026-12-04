"""Collapse-цепочки: упорядоченные repair-цепочки M_0 -> ... -> M_K
(задание теоретика 2026-12-02).

Бюджетная форма: при gamma=K каждый шаг обязан иметь e_i = 1
(падение максимального output), а сумма s_i = S_T = K + side, то есть
sum(s_i - 1) = side.  При side=1 ровно один шаг с s_i=2.

Корпуса (без новых переборов N>=8):
  1) 133 зональных side-1 задач (dr_zside_structural): цепочки для
     оптимальных ремонтов min-side минимизаторов; интерфейс шага s=2:
     две упавшие строки, outputs до/после, добавленная ячейка,
     companion-условия, каноничность тронутых строк;
  2) 363 незональных side-1 задач без gamma=K (dr_tallboundary,
     nonzone_no_alt): цепочки длины gamma=K+1, классификация отказа:
     нет двойного спада / нет продолжения / tagged;
  3) side-0 минимизаторы (выборка из zside): все s_i = 1?

Для каждого шага: rows до/после, добавленная ячейка, e_i, s_i,
изменённые outputs, упавшие excess-строки, валидность, сохранение
последнего дерева.

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_collapse_chains.py
"""
from __future__ import annotations

import json
import sys
import time
from itertools import permutations
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import dr_core as dr

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")
JSONL = OUT / "dr_collapse_chains.jsonl"
REPORT = OUT / "dr_collapse_chains_report.md"

_O: dict = {}


def oracle_for(b):
    if b not in _O:
        _O[b] = dr.ProfileOracle(b)
    return _O[b]


def net_metrics(rows, b, H):
    _, o = dr.eval_int(rows, b)
    E = max(o)
    S = sum(max(x - H, 0) for x in o)
    return o, E, S


def cells_of(rows, n):
    return frozenset((y, x) for x, r in enumerate(rows)
                     for y in range(x + 1) if (r >> y) & 1)


def chain_from_order(rows0, order, b, H, proper, canonical_rows):
    """Цепочка по порядку ячеек; None-шаг при невалидности."""
    n = len(b)
    steps = []
    cur = list(rows0)
    try:
        o_prev, E_prev, S_prev = net_metrics(tuple(cur), b, H)
    except Exception:
        return None
    for i, (cx, cy) in enumerate(order):
        new = list(cur)
        new[cx] |= 1 << cy
        new = tuple(new)
        try:
            o_new, E_new, S_new = net_metrics(new, b, H)
        except Exception:
            return None
        changed = [x for x in range(n) if o_new[x] != o_prev[x]]
        dropped = [x for x in range(n)
                   if o_prev[x] > H and o_new[x] < o_prev[x]]
        # companion: следующий источник z в строке cx после cy;
        # требуется (z-1, cy) при z-1 > cy
        srcs = sorted(y for y in range(cx + 1) if (new[cx] >> y) & 1)
        z = next((s for s in srcs if s > cy), cx)
        comp_ok = (z - 1 <= cy) or ((new[z - 1] >> cy) & 1)
        # каноничность тронутых строк до шага
        touched = {cx, z - 1}
        canon = all(cur[t] == canonical_rows[t] for t in touched
                    if 0 <= t < n)
        ltm_ok = dr.last_tree_mask(cells_of(new, n), n) == proper
        steps.append({"cell": [cx, cy], "rows_after": [hex(r) for r in new],
                      "outputs_after": list(o_new),
                      "e": E_prev - E_new, "s": S_prev - S_new,
                      "E_after": E_new, "S_after": S_new,
                      "changed_outputs": changed,
                      "dropped_excess_rows": dropped,
                      "next_source_z": z, "companion_ok": bool(comp_ok),
                      "touched_canonical": bool(canon),
                      "last_tree_preserved": bool(ltm_ok)})
        cur = list(new)
        o_prev, E_prev, S_prev = o_new, E_new, S_new
    return steps


def analyze_repair(rows0, X, b, H, proper, canonical_rows):
    """Все валидные порядки ячеек X; лучший (лексикографически по e)."""
    chains = []
    for perm in permutations(X):
        st = chain_from_order(rows0, perm, b, H, proper, canonical_rows)
        if st is not None:
            chains.append({"order": [list(c) for c in perm], "steps": st})
    return chains


def task_chains(b, H, v, depths, max_repairs=3):
    """Цепочки для min-side минимизатора задачи."""
    b = tuple(b)
    o = oracle_for(b)
    mins, q = o.minimizers(H, v)
    if not mins:
        return None
    m = min(mins, key=lambda m2: m2.S - m2.K)
    by_depths = {tuple(tr[1]): tr for tr in o.wd.trees}
    t, dd, rows0, cmask, B, proper = by_depths[tuple(m.depths)] \
        if depths is None else by_depths[tuple(depths)]
    _, o0 = dr.eval_int(rows0, b)
    K_T = max(o0) - H
    S_T = sum(max(x - H, 0) for x in o0)
    gamma, repairs = o.gamma_and_repairs(cmask, H, proper)
    out = {"b": list(b), "H": H, "v": v, "q": q,
           "tree": dr.tree_str(t, 0, o.n - 1), "depths": list(dd),
           "B": B, "K": K_T, "S": S_T, "side": S_T - K_T,
           "gamma": gamma, "n_repairs": len(repairs),
           "rows0": [hex(r) for r in rows0],
           "chains": []}
    for X in repairs[:max_repairs]:
        chains = analyze_repair(rows0, X, b, H, proper, rows0)
        for ch in chains:
            es = [(s["e"], s["s"]) for s in ch["steps"]]
            ch["es_signature"] = es
            ch["all_e1"] = all(e == 1 for e, _ in es)
            ch["sum_s"] = sum(s for _, s in es)
            # шаг с s=2: интерфейс
            for i, s in enumerate(ch["steps"]):
                if s["s"] >= 2:
                    ch.setdefault("double_steps", []).append(i)
        out["chains"].append({"augmentation": [list(c) for c in X],
                              "n_valid_orders": len(chains),
                              "chains": chains})
    return out


def main():
    t0 = time.time()
    fh = open(JSONL, "w")
    stats = Counter()

    # ---------- 1) 133 зональных side-1 ----------
    recs = [json.loads(l)
            for l in open(OUT / "dr_zside_structural.jsonl")]
    min1 = [r for r in recs
            if min(m["side"] for m in r["minimizers"]) == 1]
    print(f"зональных side-1: {len(min1)}", flush=True)
    sig133 = Counter()
    iface133 = Counter()
    for i, r in enumerate(min1):
        res = task_chains(r["b"], r["H"], r["v"], None)
        assert res is not None and res["gamma"] == res["K"], \
            f"gamma != K на {r['b']},{r['H']},{r['v']}"
        res["corpus"] = "zone_side1"
        fh.write(json.dumps(res) + "\n")
        for rep in res["chains"]:
            for ch in rep["chains"]:
                stats["zone_chains"] += 1
                sig133[tuple(ch["es_signature"])] += 1
                if not ch["all_e1"]:
                    stats["zone_e_not1"] += 1
                for di in ch.get("double_steps", []):
                    s = ch["steps"][di]
                    iface133[(tuple(s["dropped_excess_rows"]),
                              s["cell"][0] - s["cell"][1] == 1,
                              s["touched_canonical"],
                              s["companion_ok"])] += 1
        if (i + 1) % 30 == 0:
            print(f"  {i+1}/133, {time.time()-t0:.0f}s", flush=True)

    # ---------- 2) 363 незональных side-1 без gamma=K ----------
    tb = [json.loads(l) for l in open(OUT / "dr_tallboundary.jsonl")]
    noalt = [r for r in tb
             if r["delta_zone"] != 0 and not r["sdic_alternative_all_v"]]
    print(f"незональных side-1 без gamma=K: {len(noalt)}", flush=True)
    sig363 = Counter()
    fail_class = Counter()
    for i, r in enumerate(noalt):
        res = task_chains(r["b"], r["H"], r["v_used"], r["depths"],
                          max_repairs=2)
        if res is None or res["gamma"] is None:
            stats["noalt_no_repair"] += 1
            continue
        res["corpus"] = "nonzone_side1_overbudget"
        fh.write(json.dumps(res) + "\n")
        # классификация: есть ли одиночная ячейка с s>=2, и есть ли
        # цепочка с e_i=1 везде
        has_double = False
        has_alldrop = False
        for rep in res["chains"]:
            for ch in rep["chains"]:
                stats["noalt_chains"] += 1
                sig363[tuple(ch["es_signature"])] += 1
                if any(s["s"] >= 2 for s in ch["steps"]):
                    has_double = True
                if ch["all_e1"]:
                    has_alldrop = True
        if not has_double:
            fail_class["no_double_drop"] += 1
        elif not has_alldrop:
            fail_class["no_continuation_e"] += 1
        else:
            fail_class["other"] += 1
        if (i + 1) % 60 == 0:
            print(f"  {i+1}/{len(noalt)}, {time.time()-t0:.0f}s",
                  flush=True)

    # ---------- 3) side-0: выборка ----------
    side0_tasks = []
    seen = set()
    for r in recs:
        for m in r["minimizers"]:
            if m["side"] == 0 and len(side0_tasks) < 120:
                key = (tuple(r["b"]), r["H"], r["v"])
                if key not in seen:
                    seen.add(key)
                    side0_tasks.append(key)
    s0_bad = 0
    s0_chains = 0
    for b, H, v in side0_tasks:
        res = task_chains(b, H, v, None, max_repairs=1)
        if res is None:
            continue
        res["corpus"] = "side0_sample"
        fh.write(json.dumps(res) + "\n")
        for rep in res["chains"]:
            for ch in rep["chains"]:
                s0_chains += 1
                if not all(s == 1 for _, s in ch["es_signature"]):
                    s0_bad += 1
    fh.close()

    lines = ["# Collapse-цепочки", ""]
    lines.append(f"## 133 зональных side-1")
    lines.append(f"- цепочек: {stats['zone_chains']}, "
                 f"с e_i != 1: {stats['zone_e_not1']}")
    lines.append(f"- сигнатуры (e,s): ")
    for k, c in sig133.most_common(10):
        lines.append(f"  - {c}x {k}")
    lines.append(f"- интерфейсы шага s=2 (упавшие строки, соседняя "
                 f"ячейка, каноничность, companion):")
    for k, c in iface133.most_common(10):
        lines.append(f"  - {c}x {k}")
    lines.append("")
    lines.append(f"## 363 незональных side-1 (gamma=K+1)")
    lines.append(f"- цепочек: {stats['noalt_chains']}, "
                 f"задач без ремонта: {stats['noalt_no_repair']}")
    lines.append(f"- классы отказа: {dict(fail_class)}")
    lines.append(f"- сигнатуры (e,s):")
    for k, c in sig363.most_common(10):
        lines.append(f"  - {c}x {k}")
    lines.append("")
    lines.append(f"## side-0 выборка")
    lines.append(f"- задач: {len(side0_tasks)}, цепочек: {s0_chains}, "
                 f"с s_i != 1: {s0_bad}")
    lines.append(f"- время: {time.time()-t0:.0f}s")
    REPORT.write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
