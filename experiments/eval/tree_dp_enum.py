"""Допиленный tree-DP: интервальный DP с f-профилями и всеми
backpointers, корневой фильтр pi <= Q, ленивая развёртка, ядро
леммы 51 (BudgetedRecovery) на каждом дереве.

f-профиль дерева T на [lo,hi]: для каждой строки x in [lo,hi]
  f_x = min({u >= 1 : [u,x] - вершина T} ∪ {x}).
Композиция T=(L,R), разрез k: f = f_L ++ f_R', где
  f_R'[hi] = min(f_R[hi], lo) при lo >= 1, иначе f_R[hi].
pd (глубина листа 0 в last tree строчного префикса) из f:
  pd[0]=0; pd[x] = 1 + pd[f_x - 1].
pi = 2N-2 - pd[N-1] + max(0, max_x(e_x + pd_x - H)).

Полнота: ключ (f) лишь склеивает состояния; ВСЕ переходы сохранены,
развёртка перечисляет все деревья класса; pi постоянно на классе
(зависит только от f), поэтому корневой фильтр безопасен.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path("/home/work/DSE/fronts")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments/eval"))

from dr_locked_shared_scan import e_prefix
from budgeted_dp import BudgetedRecovery, check_witness


def build_dag(n):
    """states[(lo,hi)]: dict f_tuple -> list[(k, fL, fR)]."""
    states = {}
    for v in range(n):
        states[(v, v)] = {(v,): [None]}
    for length in range(2, n + 1):
        for lo in range(0, n - length + 1):
            hi = lo + length - 1
            acc = {}
            for k in range(lo + 1, hi + 1):
                for fl in states[(lo, k - 1)]:
                    for fr in states[(k, hi)]:
                        if lo >= 1:
                            fr2 = fr[:-1] + (min(fr[-1], lo),)
                        else:
                            fr2 = fr
                        f = fl + fr2
                        acc.setdefault(f, []).append((k, fl, fr))
            states[(lo, hi)] = acc
    return states


def pi_of(f, e, H, n):
    pd = [0] * n
    R = e[0] - H
    for x in range(1, n):
        pd[x] = 1 + pd[f[x] - 1]
        r = e[x] + pd[x] - H
        if r > R:
            R = r
    if R < 0:
        R = 0
    return 2 * n - 2 - pd[n - 1] + R


def unfold(states, f, lo, hi):
    """Генератор деревьев (labeled: int | (L,R)) класса f."""
    bp_list = states[(lo, hi)][f]
    if bp_list[0] is None:
        yield lo
        return
    for k, fl, fr in bp_list:
        for L in unfold(states, fl, lo, k - 1):
            for R in unfold(states, fr, k, hi):
                yield (L, R)


def recover(rec, max_trees=None, kernel_nodes=2_000_000, dag=None):
    n = len(rec["b"])
    b = tuple(rec["b"])
    chi = rec["chi"] if rec["rounded"] else list(range(n))
    H = rec["H"]
    Q = rec["C"] + rec["r"]
    e = e_prefix(b)
    t0 = time.time()
    states = dag if dag is not None else build_dag(n)
    t_dag = time.time() - t0
    root = states[(0, n - 1)]
    cands = []
    for f in root:
        pi = pi_of(f, e, H, n)
        if pi <= Q:
            cands.append((pi, f))
    cands.sort()
    tried = 0
    nodes = 0
    for pi, f in cands:
        for tree in unfold(states, f, 0, n - 1):
            if max_trees is not None and tried >= max_trees:
                return {"status": "TREE_LIMIT", "frontier_keys": len(cands),
                        "trees_tried": tried}
            br = BudgetedRecovery(b, chi, H, Q, tree, kernel_nodes)
            sol, st, cnt = br.search()
            tried += 1
            nodes += cnt["nodes"]
            if sol is not None:
                rep = check_witness(sol, rec)
                if rep["accepted"]:
                    return {"status": "RECOVERED",
                            "rows": [hex(x) for x in sol],
                            "tree_pi": pi, "frontier_keys": len(cands),
                            "trees_tried": tried, "kernel_nodes": nodes,
                            "dag_keys_root": len(root),
                            "t_dag_s": round(t_dag, 2),
                            "wall_s": round(time.time() - t0, 2)}
    return {"status": "NO_WITNESS", "frontier_keys": len(cands),
            "trees_tried": tried, "kernel_nodes": nodes,
            "t_dag_s": round(t_dag, 2),
            "wall_s": round(time.time() - t0, 2)}


if __name__ == "__main__":
    # валидация против полного перечисления N<=8
    import dr_core as dr
    from budgeted_dp import tree_candidates
    inputs = [json.loads(l) for l in open(
        ROOT / "experiments/eval/intermediate_pilot/dp_deep_inputs.jsonl")]
    small = [r for r in inputs if len(r["b"]) <= 8][:25]
    bad = 0
    for r in small:
        n = len(r["b"])
        b = tuple(r["b"])
        H, Q = r["H"], r["C"] + r["r"]
        e = e_prefix(b)
        states = build_dag(n)
        got = set()
        for f in states[(0, n - 1)]:
            pi = pi_of(f, e, H, n)
            if pi > Q:
                continue
            for t in unfold(states, f, 0, n - 1):
                from dr_some_min_atlas import labeled_cells
                rows = dr.cells_to_rows(labeled_cells(t)[0], n)
                got.add((pi, rows))
        full = {(pi, rec.rows)
                for pi, B, rec in tree_candidates(b, H, Q, n)}
        if got != full:
            bad += 1
            print("MISMATCH", r["file"], r["D"], len(full), len(got))
    print(f"валидация: {25 - bad}/25")
