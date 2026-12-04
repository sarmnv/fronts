"""Прямой бюджетный поиск сетей (honest recovery без дерева).

Поиск валидной CellMap M: размер ровно Q, max(o_b) <= H,
max(o_{b+1_chi}) == H+1 (для non-rounded chi = все листья <->
delay == H).  Построчный DFS снизу вверх; состояние — полный префикс
(строки + уровни), слияний нет.

Доказуемо полные отсечения:
  (valid)  companions всех соседних пар источников новой строки;
  (out)    o_x(b) <= H и o_x(b+) <= H+1 сразу после строки x;
  (as)     arrival-Snir для префикса: cost_x >= 2x + e_x - H
           (delay префикса <= H), e_x = e_min(b_{0..x});
  (win)    cost_x <= Q - (N-1-x)  (каждая следующая строка стоит >= 1);
  (budget) финал: cost == Q ровно.

Полнота: любой свидетель проходит все фильтры (AS — для его префиксов,
out — по определению acceptance).  Никаких beam/score/ограничений;
переполнение узлов -> UNKNOWN_STATES.
"""
from __future__ import annotations

import json
import sys
import time
from itertools import combinations
from pathlib import Path

ROOT = Path("/home/work/DSE/fronts")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments/eval"))

import dr_core as dr
from dr_locked_shared_scan import e_prefix
from budgeted_dp import levels_row, check_witness

OUT = ROOT / "experiments/eval/intermediate_pilot"


class DirectRecovery:
    def __init__(self, b, chi, H, Q, max_nodes=500_000):
        self.b = tuple(b)
        self.n = len(self.b)
        self.chi = set(chi)
        self.bp = tuple(self.b[v] + (1 if v in self.chi else 0)
                        for v in range(self.n))
        self.H = H
        self.Q = Q
        self.max_nodes = max_nodes
        n = self.n
        e = e_prefix(self.b)
        # окно стоимости префикса после строки x (строка 0 стоит 0,
        # каждая строка x>=1 стоит >= 1; arrival-Snir для префикса
        # с delay <= H: cost_x >= 2x + e_x - H)
        self.cost_lo = [max(x, 2 * x + e[x] - H) for x in range(n)]
        for x in range(1, n):
            self.cost_lo[x] = max(self.cost_lo[x], self.cost_lo[x - 1])
        self.cost_hi = [Q - (n - 1 - x) for x in range(n)]
        self.cnt = {"nodes": 0, "cut_valid": 0, "cut_output": 0,
                    "cut_window": 0, "subsets": 0, "dead_final": 0,
                    "window_excluded": 0}
        self.solution = None

    def row_ok(self, x, srcs, rows):
        for i in range(len(srcs) - 1):
            y, z = srcs[i], srcs[i + 1]
            if z - 1 > y and not ((rows[z - 1] >> y) & 1):
                return False
        return True

    def search(self):
        n, H, Q = self.n, self.H, self.Q
        rows = [0] * n
        lev_b = [None] * n
        lev_p = [None] * n
        self.solution = None

        def dfs(x, used):
            if self.solution is not None:
                return True
            if self.cnt["nodes"] >= self.max_nodes:
                return False
            if x == n:
                if used == Q and max(lev_p[i][0] for i in range(n)) == H + 1:
                    self.solution = list(rows)
                    return True
                self.cnt["dead_final"] += 1
                return False
            self.cnt["nodes"] += 1
            lo, hi = self.cost_lo[x], self.cost_hi[x]
            # стоимость строки x = 1 + |S| (бит 0 + диагональ + S)
            s_lo = max(0, lo - used - 1)
            s_hi = min(x - 1 if x >= 1 else 0, hi - used - 1)
            if s_lo > s_hi:
                self.cnt["cut_window"] += 1
                return False
            from math import comb
            m = x - 1 if x >= 1 else 0
            self.cnt["window_excluded"] += sum(
                comb(m, t) for t in range(0, min(s_lo, m + 1))) + sum(
                comb(m, t) for t in range(max(s_hi, -1) + 1, m + 1))
            cands = [y for y in range(1, x)]
            for size in range(s_lo, s_hi + 1):
                for S in combinations(cands, size):
                    self.cnt["subsets"] += 1
                    srcs = [0] + list(S) + [x]
                    if not self.row_ok(x, srcs, rows):
                        self.cnt["cut_valid"] += 1
                        continue
                    lb = levels_row(lev_b, srcs, self.b)
                    if lb[0] > H:
                        self.cnt["cut_output"] += 1
                        continue
                    lp = levels_row(lev_p, srcs, self.bp)
                    if lp[0] > H + 1:
                        self.cnt["cut_output"] += 1
                        continue
                    row = 1 | (1 << x)
                    for y in S:
                        row |= 1 << y
                    rows[x] = row
                    lev_b[x] = lb
                    lev_p[x] = lp
                    if dfs(x + 1, used + size + 1):
                        return True
                    rows[x] = 0
                    lev_b[x] = None
                    lev_p[x] = None
            return False

        rows[0] = 1
        lev_b[0] = {0: self.b[0]}
        lev_p[0] = {0: self.bp[0]}
        if self.cost_lo[0] <= 0 <= self.cost_hi[0]:
            dfs(1, 0)
        return (self.solution,
                "RECOVERED" if self.solution is not None else
                ("UNKNOWN_STATES"
                 if self.cnt["nodes"] >= self.max_nodes else "NO_WITNESS"),
                dict(self.cnt))


def run_case(rec, max_nodes=500_000):
    n = len(rec["b"])
    chi = rec["chi"] if rec["rounded"] else list(range(n))
    dr_ = DirectRecovery(tuple(rec["b"]), chi, rec["H"],
                         rec["C"] + rec["r"], max_nodes)
    t0 = time.time()
    sol, status, cnt = dr_.search()
    out = {"file": rec["file"], "D": rec["D"], "n": n, "r": rec["r"],
           "source": rec["source"], "status": status, "counters": cnt,
           "wall_s": round(time.time() - t0, 3)}
    if sol is not None:
        rep = check_witness(sol, rec)
        out["replay"] = rep
        out["rows"] = [hex(x) for x in sol]
        if not rep["accepted"]:
            out["status"] = "RECOVERED_BUT_REJECTED"
    return out


if __name__ == "__main__":
    inputs = [json.loads(l) for l in open(OUT / "dp_deep_inputs.jsonl")]
    small = [r for r in inputs if len(r["b"]) <= 7]
    from collections import Counter
    st = Counter()
    t0 = time.time()
    for r in small:
        out = run_case(r)
        st[out["status"]] += 1
        if out["status"] != "RECOVERED":
            print("FAIL:", out["file"], out["D"], out["status"],
                  out["counters"])
    print(f"N<=7: {dict(st)} за {time.time() - t0:.1f}s")


# --------------------------------------------------------- tree-DP

class TreeEnumerator:
    """Ленивое построчное перечисление канонических баз деревьев T
    с pi_T = B_T + R_T <= Q.  Без материализации всех деревьев.

    Инкрементальные инварианты (строки 0..x зафиксированы):
      (canon) для каждой соседней пары (s_i, s_{i+1}) источников строки
              x: min{ y >= s_i : y в строке s_{i+1}-1 } == s_i
              (иначе сеть не является канонической базой дерева);
      (pd)    pd_x = 1 + pd_{f_x - 1}, f_x = min положительный источник
              строки x (глубина листа 0 в last tree префикса [0..x]);
      (cut)   pi_T >= 2N-2 - (pd_x + N-1-x) + max(0, R_run) > Q ->
              отсечение (pd_{N-1} <= pd_x + N-1-x).
    Финал: pi = 2N-2 - pd_{N-1} + max(0, max_x(e_x + pd_x - H)) <= Q.
    """

    def __init__(self, b, H, Q, max_nodes=2_000_000):
        self.b = tuple(b)
        self.n = len(self.b)
        self.H = H
        self.Q = Q
        self.e = e_prefix(self.b)
        self.max_nodes = max_nodes
        self.cnt = {"nodes": 0, "cut_canon": 0, "cut_pi": 0,
                    "candidates": 0}
        self.out = []

    def canon_ok(self, x, srcs, rows):
        for i in range(len(srcs) - 1):
            s_i, s_next = srcs[i], srcs[i + 1]
            row = rows[s_next - 1]
            ok = None
            for y in range(s_i, s_next):
                if (row >> y) & 1:
                    ok = y
                    break
            if ok != s_i:
                return False
        return True

    def enumerate(self):
        n, H, Q, e = self.n, self.H, self.Q, self.e
        rows = [0] * n
        pd = [0] * n
        self.out = []

        def dfs(x, R_run):
            if self.cnt["nodes"] >= self.max_nodes:
                return
            if x == n:
                pi = 2 * n - 2 - pd[n - 1] + R_run
                if pi <= Q:
                    self.cnt["candidates"] += 1
                    self.out.append((pi, tuple(rows)))
                return
            self.cnt["nodes"] += 1
            # частичный cut: pd_{n-1} <= pd_x + (n-1-x) (для x>=1)
            if x >= 1:
                R_here = max(R_run, 0)
                lb = 2 * n - 2 - (pd[x - 1] + (n - 1 - (x - 1))) + R_here
                if lb > Q:
                    self.cnt["cut_pi"] += 1
                    return
            import itertools
            for size in range(0, x):
                for S in itertools.combinations(range(1, x), size):
                    srcs = [0] + list(S) + [x]
                    if not self.canon_ok(x, srcs, rows):
                        self.cnt["cut_canon"] += 1
                        continue
                    row = 1 | (1 << x)
                    for y in S:
                        row |= 1 << y
                    rows[x] = row
                    f = srcs[1]
                    pd[x] = 1 + pd[f - 1]
                    r_x = e[x] + pd[x] - H
                    if dfs(x + 1, max(R_run, r_x)):
                        pass
                    rows[x] = 0
            return

        rows[0] = 1
        pd[0] = 0
        # cut на старте
        self.e = e
        dfs(1, e[0] + 0 - H)
        self.out.sort(key=lambda t: t[0])
        return self.out, dict(self.cnt)
