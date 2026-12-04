"""Anchored recovery: suffix-substitution поиск с якорем на zero-defect
префиксе.  Полнота — структурная: перебор всех (Z, длина якоря) +
вырожденный якорь (чистый direct).  Acceptance — независимый replay.

Якорь: строки 0..x0 фиксированы по canonical rows Z (zero-defect
дерева).  Суффикс: построчный DFS как в direct_recovery, но стартовые
уровни/стоимость — от префикса Z; бюджет Q ровно; те же безопасные
отсечения (companions, o_x <= H / o_x+ <= H+1, AS-окно, бюджет).
"""
from __future__ import annotations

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


class AnchoredRecovery:
    def __init__(self, b, chi, H, Q, anchor_rows, max_nodes=500_000):
        """anchor_rows: кортеж rows[0..x0] префикса Z (или () — чистый
        direct)."""
        self.b = tuple(b)
        self.n = len(self.b)
        self.chi = set(chi)
        self.bp = tuple(self.b[v] + (1 if v in self.chi else 0)
                        for v in range(self.n))
        self.H = H
        self.Q = Q
        self.anchor = tuple(anchor_rows)
        self.x0 = len(self.anchor) - 1
        self.max_nodes = max_nodes
        n = self.n
        e = e_prefix(self.b)
        self.cost_lo = [max(x, 2 * x + e[x] - H) for x in range(n)]
        for x in range(1, n):
            self.cost_lo[x] = max(self.cost_lo[x], self.cost_lo[x - 1])
        self.cost_hi = [Q - (n - 1 - x) for x in range(n)]
        self.cnt = {"nodes": 0, "cut_valid": 0, "cut_output": 0,
                    "cut_window": 0, "subsets": 0, "dead_final": 0}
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
        used0 = 0
        # фиксируем якорь
        for x in range(len(self.anchor)):
            row = self.anchor[x]
            srcs = [y for y in range(x + 1) if (row >> y) & 1]
            if not self.row_ok(x, srcs, rows):
                return None, "ANCHOR_INVALID", dict(self.cnt)
            lb = levels_row(lev_b, srcs, self.b)
            lp = levels_row(lev_p, srcs, self.bp)
            if lb[0] > H or lp[0] > H + 1:
                return None, "ANCHOR_OVER_H", dict(self.cnt)
            rows[x] = row
            lev_b[x] = lb
            lev_p[x] = lp
            used0 += row.bit_count() - 1

        def dfs(x, used):
            if self.solution is not None:
                return True
            if self.cnt["nodes"] >= self.max_nodes:
                return False
            if x == n:
                if used == Q and max(lev_p[i][0]
                                     for i in range(n)) == H + 1:
                    self.solution = list(rows)
                    return True
                self.cnt["dead_final"] += 1
                return False
            self.cnt["nodes"] += 1
            lo, hi = self.cost_lo[x], self.cost_hi[x]
            s_lo = max(0, lo - used - 1)
            s_hi = min(x - 1, hi - used - 1)
            if s_lo > s_hi:
                self.cnt["cut_window"] += 1
                return False
            cands = list(range(1, x))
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

        if len(self.anchor) == 0:
            rows[0] = 1
            lev_b[0] = {0: self.b[0]}
            lev_p[0] = {0: self.bp[0]}
            dfs(1, 0)
        else:
            dfs(self.x0 + 1, used0)
        return (self.solution,
                "RECOVERED" if self.solution is not None else
                ("UNKNOWN_STATES"
                 if self.cnt["nodes"] >= self.max_nodes else "NO_WITNESS"),
                dict(self.cnt))


def zero_defect_pool(b, chi_bits, H, limit=8):
    """Пул Z: zero-defect деревья (B=C, E=H) — НЕТЕГИРОВАННОЕ
    свойство; канонический DP с ПОЛНЫМ chi (= untagged exact) + лёгкие
    вращения, отфильтрованные по B=C, E=H.  Пустой пул = (b,H)
    незонально, якорь неприменим."""
    import r1_witness_dp as dp
    from dr_some_min_atlas import labeled_cells
    from dr_rotutil import rotations_pos
    from dr_promotion_unitorder import tree_from_rows
    n = len(b)
    f = 2 * n - 2 + dr.e_min(b)
    C = f - H
    full = (1 << n) - 1
    w = dp.build_witness_k(tuple(b), full, H, 0, 0, 0)
    if w is None:
        return []
    rows0 = tuple(w["rows"])
    pool = {rows0}
    t0 = tree_from_rows(rows0, n)
    frontier = [t0]
    seen = {t0}
    while frontier and len(pool) < limit:
        t = frontier.pop()
        for nb, _, _, _ in rotations_pos(t):
            if nb in seen:
                continue
            seen.add(nb)
            cells = labeled_cells(nb)[0]
            rows = dr.cells_to_rows(cells, n)
            if sum(r.bit_count() - 1 for r in rows) != C:
                continue
            _, o = dr.eval_int(rows, b)
            if max(o) == H:
                pool.add(tuple(rows))
            frontier.append(nb)
    return sorted(pool)


def anchored_recover(rec, node_cap=200_000):
    n = len(rec["b"])
    b = tuple(rec["b"])
    chi = rec["chi"] if rec["rounded"] else list(range(n))
    cb = 0
    for v in chi:
        cb |= 1 << v
    H, Q = rec["H"], rec["C"] + rec["r"]
    t0 = time.time()
    pool = zero_defect_pool(b, cb, H)
    tried = []
    best = None
    for Z in pool:
        for x0 in range(n - 2, -1, -1):   # длинные якоря сначала
            ar = AnchoredRecovery(b, chi, H, Q, Z[:x0 + 1], node_cap)
            sol, st, cnt = ar.search()
            tried.append({"z": pool.index(Z), "x0": x0, "status": st,
                          "nodes": cnt["nodes"]})
            if sol is not None:
                rep = check_witness(sol, rec)
                if rep["accepted"]:
                    return {"status": "RECOVERED",
                            "rows": [hex(x) for x in sol],
                            "anchor_z": pool.index(Z), "x0": x0,
                            "n_pool": len(pool), "tried": len(tried),
                            "wall_s": round(time.time() - t0, 2)}
    # вырожденный якорь: чистый direct
    ar = AnchoredRecovery(b, chi, H, Q, (), node_cap)
    sol, st, cnt = ar.search()
    if sol is not None:
        rep = check_witness(sol, rec)
        if rep["accepted"]:
            return {"status": "RECOVERED_DIRECT",
                    "rows": [hex(x) for x in sol], "n_pool": len(pool),
                    "tried": len(tried) + 1,
                    "wall_s": round(time.time() - t0, 2)}
    return {"status": "UNKNOWN", "n_pool": len(pool),
            "tried": len(tried) + 1,
            "wall_s": round(time.time() - t0, 2)}
