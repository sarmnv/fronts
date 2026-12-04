"""Этап G: budgeted recovery DP с безопасными отсечениями.

Фиксированное последнее дерево T, бюджет budget = Q - B_T ячеек.
Поиск X, |X| = budget, M = M_T + X: валидная CellMap, last_tree(M) = T,
max(o_b) <= H, max(o_{b+}) == H+1 (для non-rounded chi = все листья,
что эквивалентно delay == H).

Безопасные отсечения (каждое доказуемо не теряет настоящих свидетелей):
  (tree)   ячейки только ниже u_x (начало посещаемого интервала T в
           строке x); источники >= u_x не меняются -> last_tree == T;
  (valid)  companion (z-1, y) для z = следующего выбранного источника
           строки x присутствует в уже построенном префиксе;
  (out)    o_x(b) <= H и o_x(b+) <= H+1 сразу после строки x
           (выходы завершённых строк финальны);
  (demand) k_x >= r_T(x) = e_x + d_{T,[x]}(0) - H  (AugPrefix, лемма 32
           с o_x(M) <= H); k_x — число ячеек X в строках <= x;
  (budget) |X_0| <= budget и |X_0| + |free в строках > x| >= budget.

Никакого beam search, ограничений k_aug = K, unit-descent и отсечения
по score.  Переполнение ресурсов -> UNKNOWN_STATES.

CLI: прогон одного входа из dp_deep_inputs.jsonl.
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

import dr_core as dr
from dr_some_min_atlas import labeled_cells
from dr_promotion_unitorder import tree_from_rows
from dr_locked_shared_scan import TreeRec, e_prefix

OUT = ROOT / "experiments/eval/intermediate_pilot"


def levels_row(prev_levels, srcs, arr):
    """cur: {y: L(x,y)} для отсортированных источников srcs (включая x)."""
    cur = {srcs[-1]: arr[srcs[-1]]}
    for k in range(len(srcs) - 2, -1, -1):
        y, ell = srcs[k], srcs[k + 1]
        prev = arr[y] if ell - 1 == y else prev_levels[ell - 1][y]
        cur[y] = 1 + max(cur[ell], prev)
    return cur


def visited_starts(t, n):
    """u_x — начало посещаемого интервала (u_x, x) рекурсии last_tree
    канонической базы M_T.  Цепочка строки x: {0} ∪ древесные источники
    ∪ {x} (бит 0 и диагональ входят в рекурсию наравне с ячейками
    дерева); без них теряются крайние посылки (0, t_1-1) и (t_m, x-1).
    Контрпример рецензии: M_T=(1,3,5,9), X={(2,1)} меняет last tree."""
    cells = labeled_cells(t)[0]
    u = {}
    stack = [(0, n - 1)]
    while stack:
        lo, x = stack.pop()
        if lo == x:
            continue
        u[x] = lo
        srcs = sorted(y for y in
                      ({0} | {yy for (yy, v) in cells if v == x}
                       | {x}) if y >= lo)
        for i in range(len(srcs) - 1):
            stack.append((srcs[i], srcs[i + 1] - 1))
    return u


class BudgetedRecovery:
    def __init__(self, b, chi, H, Q, tree, max_nodes=2_000_000):
        self.b = tuple(b)
        self.n = len(self.b)
        self.chi = set(chi)
        self.bp = tuple(self.b[v] + (1 if v in self.chi else 0)
                        for v in range(self.n))
        self.H = H
        self.Q = Q
        self.tree = tree
        self.max_nodes = max_nodes
        n = self.n
        cells = labeled_cells(tree)[0]
        self.base = dr.cells_to_rows(cells, n)
        self.B_T = sum(r.bit_count() - 1 for r in self.base)
        self.budget = Q - self.B_T
        rec = TreeRec(tree, n)
        e = e_prefix(self.b)
        self.demand = [e[x] + rec.pd[x] - H for x in range(n)]  # r_T(x)
        u = visited_starts(tree, n)
        self.free = [sorted(y for y in range(1, x)
                            if not (self.base[x] >> y) & 1
                            and (x not in u or y < u[x]))
                     for x in range(n)]
        self.free_after = [0] * (n + 1)
        for x in range(n - 1, -1, -1):
            self.free_after[x] = self.free_after[x + 1] + len(self.free[x])
        # уровни базы для o_T / demand уже в rec; счётчики
        self.cnt = {"nodes": 0, "cut_budget": 0, "cut_demand": 0,
                    "cut_output": 0, "cut_valid": 0, "subsets": 0,
                    "solutions": 0, "budget_excluded": 0}
        self.solution = None

    # ---------- companion-фильтр подмножества строки ----------
    def row_ok(self, x, S, rows):
        """Companion-условие для ВСЕХ источников новой строки x:
        для каждой пары соседних (y, z) требуется (z-1, y) при
        z-1 > y.  Добавление ячеек меняет next-source и для базовых
        ячеек, поэтому проверять только S недостаточно."""
        srcs = sorted(set(S) | {y for y in range(x + 1)
                                if (self.base[x] >> y) & 1})
        for i in range(len(srcs) - 1):
            y, z = srcs[i], srcs[i + 1]
            if z - 1 > y and not ((rows[z - 1] >> y) & 1):
                return False
        return True

    def subsets(self, x, budget_left):
        """Подмножества free[x] по возрастанию размера (<= budget_left)."""
        fr = self.free[x]
        import itertools
        from math import comb
        cap = min(len(fr), budget_left)
        self.cnt["budget_excluded"] += sum(
            comb(len(fr), t) for t in range(cap + 1, len(fr) + 1))
        for size in range(0, cap + 1):
            for S in itertools.combinations(fr, size):
                self.cnt["subsets"] += 1
                yield list(S)

    def search(self):
        n, H = self.n, self.H
        rows = [0] * n
        lev_b = [None] * n
        lev_p = [None] * n
        self.solution = None

        def dfs(x, used, k_cum):
            if self.solution is not None:
                return True
            if self.cnt["nodes"] >= self.max_nodes:
                return False
            if x == n:
                # финал: max(o_b) <= H уже по строкам; tagged ровно H+1
                mx = max(lev_p[i][0] for i in range(n))
                if used == self.budget and mx == H + 1:
                    self.solution = list(rows)
                    self.cnt["solutions"] += 1
                    return True
                return False
            self.cnt["nodes"] += 1
            if used > self.budget or \
                    used + self.free_after[x] < self.budget:
                self.cnt["cut_budget"] += 1
                return False
            for S in self.subsets(x, self.budget - used):
                if not self.row_ok(x, S, rows):
                    self.cnt["cut_valid"] += 1
                    continue
                row = self.base[x]
                for y in S:
                    row |= 1 << y
                srcs = [y for y in range(x + 1) if (row >> y) & 1]
                lb = levels_row(lev_b, srcs, self.b)
                if lb[0] > H:
                    self.cnt["cut_output"] += 1
                    continue
                lp = levels_row(lev_p, srcs, self.bp)
                if lp[0] > H + 1:
                    self.cnt["cut_output"] += 1
                    continue
                k2 = k_cum + len(S)
                if k2 < self.demand[x]:
                    self.cnt["cut_demand"] += 1
                    continue
                rows[x] = row
                lev_b[x] = lb
                lev_p[x] = lp
                if dfs(x + 1, used + len(S), k2):
                    return True
                rows[x] = 0
                lev_b[x] = None
                lev_p[x] = None
            return False

        # строка 0: источников нет
        rows[0] = self.base[0]
        lev_b[0] = {0: self.b[0]}
        lev_p[0] = {0: self.bp[0]}
        ok0 = self.demand[0] <= 0
        found = dfs(1, 0, 0) if ok0 else False
        status = ("RECOVERED" if self.solution is not None else
                  "UNKNOWN_STATES" if self.cnt["nodes"] >= self.max_nodes
                  else "NO_WITNESS_FOR_TREE")
        return self.solution, status, dict(self.cnt)


def load_input(file, D):
    for l in open(OUT / "dp_deep_inputs.jsonl"):
        r = json.loads(l)
        if r["file"] == file and r["D"] == D:
            return r
    raise KeyError((file, D))


def check_witness(rows, rec):
    rows = tuple(rows)
    n = len(rec["b"])
    b = tuple(rec["b"])
    chi = set(rec["chi"]) if rec["rounded"] else set(range(n))
    from fronts.cellmap.model import check_validity
    ok, _ = check_validity(rows, n)
    cost = sum(r.bit_count() - 1 for r in rows)
    _, o_b = dr.eval_int(rows, b)
    bp = tuple(b[v] + (1 if v in chi else 0) for v in range(n))
    _, o_bp = dr.eval_int(rows, bp)
    H = rec["H"]
    return {"valid": bool(ok), "size": cost,
            "size_eq_Q": bool(cost == rec["C"] + rec["r"]),
            "max_b": max(o_b), "max_bp": max(o_bp),
            "accepted": bool(ok and cost == rec["C"] + rec["r"]
                             and max(o_b) <= H and max(o_bp) == H + 1)}


def run_case(file, D, max_nodes=2_000_000):
    rec = load_input(file, D)
    n = len(rec["b"])
    chi = rec["chi"] if rec["rounded"] else list(range(n))
    rows_exp = tuple(int(h, 16) for h in rec["expected_rows"])
    t_T = tree_from_rows(rows_exp, n)
    br = BudgetedRecovery(tuple(rec["b"]), chi, rec["H"],
                          rec["C"] + rec["r"], t_T, max_nodes)
    t0 = time.time()
    sol, status, cnt = br.search()
    el = time.time() - t0
    out = {"file": file, "D": D, "n": n, "r": rec["r"],
           "budget": br.budget, "B_T": br.B_T,
           "n_free": sum(len(f) for f in br.free),
           "status": status, "counters": cnt, "wall_s": round(el, 2),
           "tree_guided": True}
    if sol is not None:
        out["rows"] = [hex(x) for x in sol]
        out["replay"] = check_witness(sol, rec)
        out["same_as_expected"] = bool(tuple(sol) == rows_exp)
    return out


if __name__ == "__main__":
    # обязательные регрессии G.4
    for file, D in (("47831946f60a94ce.json", "113811/5000"),
                    ("47831946f60a94ce.json", "128823/10000")):
        out = run_case(file, D)
        print(json.dumps(out, ensure_ascii=False, indent=1), flush=True)


# ---------------------------------------------------------- tree level

def tree_candidates(b, H, Q, n):
    """Деревья с pi_T = B_T + R_T <= Q, отсортированные по (pi, B).

    pi — depth-only нижняя оценка размера точного свидетеля с этим
    последним деревом (|X| >= R_T, лемма 32): outputs не нужны.
    Полное перечисление деревьев — честно для N <= ~12."""
    from dr_locked_shared_scan import trees_of, e_prefix
    e = e_prefix(b)
    cands = []
    for rec in trees_of(n):
        if rec.B > Q:
            continue
        R = max(0, max(e[x] + rec.pd[x] - H for x in range(n)))
        pi = rec.B + R
        if pi <= Q:
            cands.append((pi, rec.B, rec))
    cands.sort(key=lambda t: (t[0], t[1]))
    return cands


def honest_recover(rec_input, max_trees=None, max_nodes=2_000_000):
    """Полное восстановление без наведения: перебор деревьев pi <= Q,
    для каждого — budgeted augmentation search; стоп на первом
    replay-принятом свидетеле."""
    n = len(rec_input["b"])
    b = tuple(rec_input["b"])
    chi = rec_input["chi"] if rec_input["rounded"] else list(range(n))
    H = rec_input["H"]
    Q = rec_input["C"] + rec_input["r"]
    cands = tree_candidates(b, H, Q, n)
    tried = 0
    total_nodes = 0
    t0 = time.time()
    for pi, B, trec in cands:
        if max_trees is not None and tried >= max_trees:
            break
        br = BudgetedRecovery(b, chi, H, Q, trec.t, max_nodes)
        sol, status, cnt = br.search()
        tried += 1
        total_nodes += cnt["nodes"]
        if sol is not None:
            rep = check_witness(sol, rec_input)
            if rep["accepted"]:
                return {"status": "RECOVERED", "rows": [hex(x) for x in sol],
                        "replay": rep, "tree_pi": pi, "tree_B": B,
                        "frontier": len(cands), "trees_tried": tried,
                        "total_nodes": total_nodes,
                        "wall_s": round(time.time() - t0, 3)}
    return {"status": "NO_WITNESS", "frontier": len(cands),
            "trees_tried": tried, "total_nodes": total_nodes,
            "wall_s": round(time.time() - t0, 3)}
