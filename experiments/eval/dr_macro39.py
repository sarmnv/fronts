"""Макроструктура 39 многошаговых DEx-путей (задание теоретика
2026-12-02, основное).

Для каждого из 39 lower-only деревьев с кратчайшим путём длины >= 2:

1. Интерфейсный атлас вращений выбранного (кратчайшего) пути: для
   каждого шага rot_pos/span/dir, alpha, beta, gamma, P, U_T, U_R,
   V_T, V_R, проверка формул (RotLevels)/(RotMid)/(LeftMid)/(LeftRoot),
   Delta B/K/S/side/p_H, D, tagged-критичность, q-допустимость, условия
   (LeftDrop)/(LeftStable) и R-сертификата леммы 21, упавшие
   excess-строки.

2. Регулярный путь: Dijkstra по полному графу вращений (все деревья
   ширины n) с лексикографической стоимостью
     (# шагов вне лемм 21/22, # потерь q-допустимости,
      max (p_H - q), длина)
   до ближайшего lower-side минимизатора.  Сравнение с кратчайшим.

3. Разметка шагов: L_CERT | R_CERT | SIDE_DROP | PREPARES_L | Q_DROP |
   UNRESOLVED (приоритет в этом порядке; PREPARES_L — шаг, после
   которого условия (LeftDrop)/(LeftStable) последующего L_CERT-шага
   того же узла начинают выполняться).

4. Проверка двухфазной гипотезы: префиксные R-подготовки, затем
   L-операции, последний шаг — сертификат.

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_macro39.py
"""
from __future__ import annotations

import heapq
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import dr_core as dr
from dr_some_min_atlas import to_labeled, labeled_str
from dr_rotutil import (rotations_pos, rotation_interface, step_metrics,
                        step_certificate, tree_rows)

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")
SRC = OUT / "dr_dex_atlas.jsonl"
JSONL = OUT / "dr_macro39.jsonl"
REPORT = OUT / "dr_macro39_report.md"


# ------------------------------------------------------------ task data

class TaskGraph:
    """Граф вращений ширины n с кэшем метрик и интерфейсов для задачи."""

    def __init__(self, b, H, v, q):
        self.b, self.H, self.v, self.q = b, H, v, q
        self.n = len(b)
        self.trees = {}          # key -> labeled tree
        self.metrics = {}        # key -> step_metrics
        self.adj = {}            # key -> [(key2, pos, dir, span)]
        for t0 in dr.gen_trees(0, self.n - 1):
            t = to_labeled(t0, 0, self.n - 1)
            key = labeled_str(t)
            self.trees[key] = t
            self.metrics[key] = step_metrics(t, b, H, v)
        for key, t in self.trees.items():
            self.adj[key] = [(labeled_str(t2), pos, drc, span)
                             for t2, pos, drc, span in rotations_pos(t)]
        self._iface = {}

    def interface(self, key, key2, pos, drc):
        ck = (key, key2)
        if ck not in self._iface:
            self._iface[ck] = rotation_interface(
                self.trees[key], self.trees[key2], pos, drc, self.b,
                self.H)
        return self._iface[ck]

    def edge_cost(self, key, key2, pos, drc):
        """(uncovered, loss, defect, 1) + разметка."""
        it = self.interface(key, key2, pos, drc)
        m1, m2 = self.metrics[key], self.metrics[key2]
        cert = step_certificate(it, drc, m1, m2)
        covered = cert.get("L_CERT") or cert.get("R_CERT")
        loss = 0 if m2["q_admissible"] else 1
        defect = max(0, m2["p_H"] - self.q)
        return (0 if covered else 1, loss, defect, 1), cert, it

    def dijkstra(self, src, targets):
        """Лексикографический min-cost путь до ближайшей цели."""
        start = (0, 0, 0, 0)
        dist = {src: start}
        prev = {src: None}
        pq = [(start, src)]
        while pq:
            c, key = heapq.heappop(pq)
            if c > dist.get(key, (9e9,) * 4):
                continue
            if key in targets:
                path = []
                k = key
                while k is not None:
                    path.append(k)
                    k = prev[k]
                path.reverse()
                return c, path
            for key2, pos, drc, span in self.adj[key]:
                ec, _, _ = self.edge_cost(key, key2, pos, drc)
                nc = (c[0] + ec[0], c[1] + ec[1], max(c[2], ec[2]),
                      c[3] + ec[3])
                if nc < dist.get(key2, (9e9,) * 4):
                    dist[key2] = nc
                    prev[key2] = key
                    heapq.heappush(pq, (nc, key2))
        return None, None


# ------------------------------------------------------------ labels

def label_steps(g: TaskGraph, path, recorded=None):
    """Разметка шагов пути + полные интерфейсы.
    recorded: необязательный список (pos, dir) из атласа для шагов 1.."""
    steps = []
    for i, key in enumerate(path):
        m = g.metrics[key]
        rec = {"tree": key, "B": m["B"], "K": m["K"], "S": m["S"],
               "side": m["side"], "p_H": m["p_H"], "D": m["D"],
               "q_admissible": m["q_admissible"],
               "crit_leaves": m["crit_leaves"],
               "excess_rows": m["excess_rows"]}
        if i > 0:
            prev_key = path[i - 1]
            if recorded and recorded[i][0] is not None:
                pos, drc = tuple(recorded[i][0]), recorded[i][1]
            else:
                _, pos, drc, _ = [e for e in g.adj[prev_key]
                                  if e[0] == key][0]
            ec, cert, it = g.edge_cost(prev_key, key, pos, drc)
            rec.update({"rot_pos": list(pos), "rot_dir": drc,
                        "rot_span": list(it["span"]), "interface": it,
                        "cost": list(ec), "cert": cert})
        steps.append(rec)

    # PREPARES_L: шаг i, после которого условия L22 узла какого-то
    # последующего L_CERT-шага j начинают выполняться (до i не
    # выполнялись).  Проверяем по деревьям пути.
    lcert_nodes = []
    for j in range(1, len(steps)):
        if steps[j].get("cert", {}).get("L_CERT"):
            lcert_nodes.append(j)
    for i in range(1, len(steps)):
        st = steps[i]
        if st.get("cert", {}).get("L_CERT") or st.get("cert", {}).get("R_CERT"):
            st["label"] = "L_CERT" if st["cert"].get("L_CERT") else "R_CERT"
            continue
        if st["side"] < steps[i - 1]["side"]:
            st["label"] = "SIDE_DROP"
            continue
        prepared = False
        for j in lcert_nodes:
            if j <= i:
                continue
            node_pos = steps[j]["rot_pos"]
            # условия L22 для этого узла на дереве до шага i и после
            def l22_ok(tree_key):
                t = g.trees[tree_key]
                node = t
                for p in node_pos:
                    node = node[p]
                from dr_rotutil import rot_subtree_spans, levels_of
                (lo_A, hi_A), (lo_B, hi_B), (lo_C, hi_C), (lo_I, hi_I) = \
                    rot_subtree_spans(node, "L")
                if lo_I == 0:
                    return False
                rows = tree_rows(t, g.n)
                lev = levels_of(rows, g.b)
                _, o = dr.eval_int(rows, g.b)
                alpha = lev[hi_A][lo_A]
                beta = lev[hi_B][lo_B]
                gamma = lev[hi_C][lo_C]
                P = o[lo_I - 1]
                return (P >= max(alpha, beta) + 2 and P + 2 > g.H and
                        alpha <= max(beta, gamma) and
                        gamma <= max(alpha, beta))
            if not l22_ok(path[i - 1]) and l22_ok(path[i]):
                prepared = True
                break
        if prepared:
            st["label"] = "PREPARES_L"
        elif st["interface"]["d"] > 0 or any(
                a > b2 for a, b2 in zip(st["interface"]["outputs_before"],
                                        st["interface"]["outputs_after"])):
            st["label"] = "Q_DROP"
        else:
            st["label"] = "UNRESOLVED"
    steps[0]["label"] = "START"
    return steps


# ------------------------------------------------------------ main

def main():
    t0 = time.time()
    recs = [json.loads(l) for l in open(SRC)]
    longs = [r for r in recs
             if r["cluster_key"] and r["cluster_key"]["length"] >= 2]
    print(f"многошаговых: {len(longs)}", flush=True)
    assert len(longs) == 39

    out = []
    for idx, r in enumerate(longs):
        b = tuple(r["b"])
        H, v, q = r["H"], r["v"], r["q"]
        n = len(b)
        g = TaskGraph(b, H, v, q)
        src_key = r["tree"]
        o = dr.ProfileOracle(b)
        by_depths = {tuple(tr[1]): tr[0] for tr in o.wd.trees}
        targets = {labeled_str(to_labeled(by_depths[tuple(lm["depths"])],
                                          0, n - 1))
                   for lm in r["lower_side"]}
        # кратчайший путь из атласа (к записи с минимальной длиной)
        shortest = min(r["rotation_paths"], key=lambda p: p["length"])
        short_path_keys = [s["tree"] for s in shortest["steps"]]
        recorded = [(s.get("rot_pos"), s.get("rot_dir"))
                    for s in shortest["steps"]]
        short_steps = label_steps(g, short_path_keys, recorded)
        short_cost = [
            sum(s["cost"][0] for s in short_steps[1:]),
            sum(s["cost"][1] for s in short_steps[1:]),
            max((s["cost"][2] for s in short_steps[1:]), default=0),
            len(short_steps) - 1]

        # регулярный путь
        reg_cost, reg_keys = g.dijkstra(src_key, targets)
        reg_steps = label_steps(g, reg_keys) if reg_keys else None

        out.append({"b": list(b), "H": H, "v": v, "q": q,
                    "tree": src_key, "depths": r["depths"],
                    "side": r["side"],
                    "n_lower_side": r["n_lower_side"],
                    "shortest": {"cost": short_cost, "steps": short_steps},
                    "regular": {"cost": list(reg_cost) if reg_cost else None,
                                "steps": reg_steps}})
        print(f"{idx+1}/39: short={short_cost} reg={list(reg_cost) if reg_cost else None}, "
              f"{time.time()-t0:.0f}s", flush=True)

    with open(JSONL, "w") as fh:
        for c in out:
            fh.write(json.dumps(c) + "\n")

    # --- агрегаты ---
    lines = ["# Макроструктура 39 многошаговых DEx-путей", ""]
    improved = sum(1 for c in out
                   if c["regular"]["cost"] < c["shortest"]["cost"])
    lines.append(f"- записей: {len(out)}")
    lines.append(f"- регулярный путь строго лучше кратчайшего "
                 f"(лексикографически): {improved}")
    cost_dist = Counter(tuple(c["regular"]["cost"]) for c in out)
    lines.append("- распределение стоимостей регулярных путей "
                 "(uncovered, losses, max defect, len):")
    for k, cnt in sorted(cost_dist.items()):
        lines.append(f"  - {cnt}x {k}")
    zero_unc = sum(1 for c in out if c["regular"]["cost"][0] == 0)
    lines.append(f"- путей, полностью покрытых леммами 21/22: {zero_unc}")
    lab_pat = Counter(tuple(s["label"] for s in c["regular"]["steps"][1:])
                      for c in out)
    lines.append("- паттерны разметки регулярных путей:")
    for k, cnt in lab_pat.most_common():
        lines.append(f"  - {cnt}x {' -> '.join(k)}")
    short_lab = Counter(tuple(s["label"] for s in c["shortest"]["steps"][1:])
                        for c in out)
    lines.append("- паттерны разметки кратчайших путей:")
    for k, cnt in short_lab.most_common():
        lines.append(f"  - {cnt}x {' -> '.join(k)}")
    lines.append(f"- время: {time.time()-t0:.0f}s")
    REPORT.write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
