"""DEx-атлас: классификация 84 lower-only деревьев (задание теоретика
2026-12-02, часть 2).

Lower-only дерево: q-минимизатор T зональной содержательной задачи с
side(T) > 0 и без tree-preserving DomIns-вставки с Delta S >= 2
(DomIns^*(T) ложно) — (DEx) обязана покрывать его lower-side
альтернативой.

Для каждого из 84 (задача, дерево):
  - первая excess-цепь (FirstSource-предшественники от наибольшей
    excess-строки) и все соседние голые пары на ней;
  - для каждой голой пары (x-1, x): P, Q, причина отказа DomIns
    (no_domination / not_tree_preserving / blocked_dS<2);
  - все lower-side q-минимизаторы и кратчайшие вращательные пути
    (BFS по ассоциативным поворотам) с полными метриками каждого
    промежуточного дерева: B, K, S, side, D, E, глубины, outputs,
    tagged-критичные листья, позиция/направление/span поворота;
  - кластерный ключ: (длина пути, типы поворотов, Delta B, Delta K,
    Delta side, сохранение p_H, допустимость промежуточных деревьев).

Корпус: dr_zside_structural.jsonl (без новых переборов).  Все
величины пересчитываются независимо из rows (replay), а не берутся
из агрегатов атласа.

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_dex_atlas.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import dr_core as dr
from dr_some_min_atlas import to_labeled
from dr_rotutil import (path_with_metrics, levels_of, bare, first_descent,
                        domins_candidates, insert_measure, excess_chains)

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")
SRC = OUT / "dr_zside_structural.jsonl"
JSONL = OUT / "dr_dex_atlas.jsonl"
REPORT = OUT / "dr_dex_report.md"

_O: dict = {}


def oracle_for(b):
    if b not in _O:
        _O[b] = dr.ProfileOracle(b)
    return _O[b]


def fail_reason(rows, b, H, proper, cd):
    """Причина, по которой голая пара не даёт DomIns^*."""
    if not cd["domination"]:
        return {"reason": "no_domination",
                "detail": f"Q={cd['Q']} < P={cd['P']}"}
    meas = insert_measure(rows, b, H, cd["x"], proper)
    if not meas["tree_preserved"]:
        return {"reason": "not_tree_preserving",
                "detail": f"dS={meas['delta_S']}",
                "measure": meas}
    if meas["delta_S"] < 2:
        return {"reason": "blocked_dS_lt_2",
                "detail": f"dS={meas['delta_S']}",
                "measure": meas}
    return {"reason": "OK_DomIns_star", "measure": meas}


def analyze(rec, m):
    b = tuple(rec["b"])
    H, v, q = rec["H"], rec["v"], rec["q"]
    n = len(b)
    o = oracle_for(b)
    by_depths = {tuple(tr[1]): tr for tr in o.wd.trees}
    t, depths, rows, cmask, B_T, proper = by_depths[tuple(m["depths"])]

    # --- независимый replay метрик дерева ---
    _, ot = dr.eval_int(rows, b)
    E = max(ot)
    K = E - H
    S = sum(max(x - H, 0) for x in ot)
    assert (B_T, K, S) == (m["B"], m["K"], m["S"]), "replay не сошёлся"
    assert B_T + K == q, "q-минимальность не подтверждена"
    side = S - K

    # --- excess-цепи и голые пары ---
    chains = excess_chains(rows, b, H)
    chain_rows = {c["row"] for c in chains["first_chain"]}
    pairs = []
    for cd in domins_candidates(rows, b):
        x = cd["x"]
        fr = fail_reason(rows, b, H, proper, cd)
        pairs.append({"x": x, "pair": [x - 1, x], "Q": cd["Q"], "P": cd["P"],
                      "domination": cd["domination"],
                      "on_first_chain": (x in chain_rows or
                                         (x - 1) in chain_rows),
                      "excess_pair": (ot[x] > H or ot[x - 1] > H),
                      **fr})
    # пары, где хотя бы одна строка не голая (для полноты — только на цепи)
    nonbare_on_chain = [
        x for x in range(2, n)
        if (x in chain_rows or (x - 1) in chain_rows)
        and not ((rows[x] >> (x - 1)) & 1)
        and not (bare(rows[x - 1], x - 1) and bare(rows[x], x))]

    # --- lower-side минимизаторы (перепроверка по всем деревьям) ---
    outs = o.tree_outputs()
    cand = []
    for (t2, d2, r2, c2, B2, p2), ot2 in zip(o.wd.trees, outs):
        if ot2[-1] != H or b[v] + d2[v] != H:
            continue
        E2 = max(ot2)
        K2 = E2 - H
        S2 = sum(max(x - H, 0) for x in ot2)
        cand.append((B2 + K2, d2, B2, K2, S2))
    q2 = min(c[0] for c in cand)
    assert q2 == q
    lower = [{"depths": list(d2), "B": B2, "K": K2, "S": S2,
              "side": S2 - K2}
             for p, d2, B2, K2, S2 in cand if p == q and S2 - K2 < side]

    # --- вращательные пути ---
    src = to_labeled(t, 0, n - 1)
    paths = []
    for lm in lower:
        dst = to_labeled(by_depths[tuple(lm["depths"])][0], 0, n - 1)
        pm = path_with_metrics(src, dst, b, H, v)
        if pm is None:
            continue
        paths.append({"to_depths": lm["depths"], "to_side": lm["side"],
                      "length": len(pm) - 1, "steps": pm})

    # --- кластерный ключ по кратчайшему пути (минимальная длина) ---
    key = None
    if paths:
        shortest = min(paths, key=lambda p: p["length"])
        dirs = tuple(s["rot_dir"] for s in shortest["steps"][1:])
        spans = tuple(tuple(s["rot_span"]) for s in shortest["steps"][1:])
        first, last = shortest["steps"][0], shortest["steps"][-1]
        mid = shortest["steps"][1:-1]
        key = {"length": shortest["length"],
               "dirs": list(dirs), "spans": [list(s) for s in spans],
               "dB": last["B"] - first["B"],
               "dK": last["K"] - first["K"],
               "dside": last["side"] - first["side"],
               "pH_preserved": all(s["p_H"] == q for s in shortest["steps"]),
               "all_admissible": all(s["q_admissible"]
                                     for s in shortest["steps"]),
               "mid_pH": [s["p_H"] for s in mid],
               "mid_admissible": [s["q_admissible"] for s in mid]}

    return {"b": list(b), "H": H, "v": v, "q": q,
            "tree": m["tree"], "depths": list(depths),
            "rows": [hex(r) for r in rows],
            "outputs": list(ot),
            "B": B_T, "K": K, "S": S, "side": side,
            "excess_chains": chains,
            "bare_pairs": pairs,
            "nonbare_pairs_on_chain": nonbare_on_chain,
            "lower_side": lower, "n_lower_side": len(lower),
            "rotation_paths": paths,
            "cluster_key": key}


def main():
    t0 = time.time()
    recs = [json.loads(l) for l in open(SRC)]
    # отбор 84 lower-only (перепроверка условия из сырых данных)
    targets = []
    for r in recs:
        domins_star = set()
        for c in r["dominated_candidates"]:
            mm = c["measure"]
            if c["domination"] and mm["delta_S"] >= 2 and mm["tree_preserved"]:
                domins_star.add(c["tree"])
        for m in r["minimizers"]:
            if m["side"] > 0 and m["tree"] not in domins_star:
                targets.append((r, m))
    print(f"lower-only деревьев: {len(targets)}", flush=True)
    assert len(targets) == 84, f"ожидалось 84, получено {len(targets)}"

    out = []
    for i, (r, m) in enumerate(targets):
        out.append(analyze(r, m))
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/84, {time.time()-t0:.0f}s", flush=True)

    with open(JSONL, "w") as fh:
        for c in out:
            fh.write(json.dumps(c) + "\n")

    # --- агрегаты ---
    reasons = Counter()
    for c in out:
        rs = {p["reason"] for p in c["bare_pairs"]}
        if not c["bare_pairs"]:
            reasons["no_bare_pairs"] += 1
        for rr in rs:
            reasons[rr] += 1
    n_lower = Counter(c["n_lower_side"] for c in out)
    clusters = Counter()
    reps = {}
    for c in out:
        k = c["cluster_key"]
        if k is None:
            clusters["no_path"] += 1
            continue
        sig = (k["length"], tuple(k["dirs"]), k["dB"], k["dK"], k["dside"],
               k["pH_preserved"], k["all_admissible"])
        clusters[sig] += 1
        reps.setdefault(sig, (c["b"], c["H"], c["v"], c["tree"]))

    lines = ["# DEx-атлас: 84 lower-only дерева", ""]
    lines.append(f"- деревьев: {len(out)}")
    lines.append(f"- причины отказа DomIns (по деревьям, с пересечениями): "
                 f"{dict(reasons)}")
    lines.append(f"- число lower-side минимизаторов: {dict(n_lower)}")
    lines.append(f"- без lower-side альтернативы: "
                 f"{sum(1 for c in out if c['n_lower_side'] == 0)}")
    lines.append("")
    lines.append("## Кластеры кратчайших вращательных путей")
    lines.append("(длина, направления, dB, dK, dside, p_H сохранён, "
                 "все шаги допустимы)")
    for sig, cnt in clusters.most_common():
        lines.append(f"- {cnt}x {sig}  пример: {reps.get(sig)}")
    lines.append(f"- время: {time.time()-t0:.0f}s")
    REPORT.write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
