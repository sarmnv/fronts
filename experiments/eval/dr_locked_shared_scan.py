"""Задание (11) §6: LockedRho и SharedCutRepair.

Срез: N=7, b_i in {0,1,2,3}, все допустимые H, singleton-классы chi={v}.
Регрессии: N=7 b in {0,1,2} (опубликованные числа скана 6.85) и
N=6 b in {0,1,2} (280 untight locked, 0 активных).

Определения (теордокумент (13), разделы 6.76-6.87):
  e_x      = e_min(b_{0..x})
  B_T(x)   = 2x - d_{T,[x]}(0)   (размер строчного префикса базы)
  d_{T,[x]}(0) — глубина листа 0 в последнем дереве сети rows[0..x]
  r_T(x)   = e_x + d_{T,[x]}(0) - H
  R_T      = max_x (r_T(x))_+ ;  pi_T = B_T + R_T
  K_T      = E_T - H (E_T = max полных outputs канонической базы)
  tight    <=> R_T == K_T ;  untight <=> R_T < K_T
  delta_T  = B_T - C ;  Phi_T = K_T - R_T
  rho_v    = q_v - C ; активность: q_v > C ; зональность: zero-defect
             дерево (B == C, E == H); кросс-чек s_exact(H) == C.

Locked (6.83-6.85): untight tagged-дерево в форме (InitialCombBarrier)
P=(L_k,(k+1,C)), v in C, и никакое вращение внутри C не углубляет v
(эквивалентно: C — path-comb вокруг v; проверяются обе формы).

SharedCutRepair (6.86): tight q_v-минимизаторы с rho>=2 и excess раньше
окна W_m = {m-K+1..m}, m = первая максимальная строка.  Для них полное
перечисление exact K-repairs (скан сетей + кросс-чек подмножествами при
K<=3), common cells, DomIns, residual-завершения.

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_locked_shared_scan.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations, product
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")

import dr_core as dr
from dr_some_min_atlas import labeled_cells, labeled_depths, labeled_str
from dr_rotutil import rotations_pos, leaf_span, levels_of

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")


# ---------------------------------------------------------------- trees

def gen_labeled(lo, hi):
    if lo == hi:
        return [lo]
    out = []
    for k in range(lo + 1, hi + 1):
        for l in gen_labeled(lo, k - 1):
            for r in gen_labeled(k, hi):
                out.append((l, r))
    return out


def last_tree_upto(cells, top, n):
    """Ячейки последнего дерева выхода top (как dr.last_tree_mask, но
    с произвольным верхним выходом)."""
    out = 0
    stack = [(0, top)]
    while stack:
        u, x = stack.pop()
        if u == x:
            continue
        srcs = sorted(uu for uu, vv in cells if vv == x and uu >= u)
        assert srcs and srcs[0] == u and srcs[-1] == x
        for i in range(len(srcs) - 1):
            yi, z = srcs[i], srcs[i + 1]
            out |= 1 << (x * n + yi)
            stack.append((yi, z - 1))
    return out


class TreeRec:
    __slots__ = ("t", "s", "cells", "rows", "cmask", "proper", "B",
                 "depths", "pd")

    def __init__(self, t, n):
        self.t = t
        self.s = labeled_str(t)
        cells, _, _ = labeled_cells(t)
        self.cells = cells
        self.rows = dr.cells_to_rows(cells, n)
        self.cmask = dr.rows_mask(self.rows, n)
        self.proper = dr.cells_mask(cells, n)
        self.B = sum(r.bit_count() - 1 for r in self.rows)
        d = labeled_depths(t)
        self.depths = tuple(d[v] for v in range(n))
        # pd[x] = d_{T,[x]}(0): глубина листа 0 в последнем дереве
        # строчного префикса rows[0..x]
        pd = []
        for x in range(n):
            pcells = set()
            for y in range(x + 1):
                pcells.add((0, y))
                pcells.add((y, y))
            for (u, v) in cells:
                if v <= x:
                    pcells.add((u, v))
            ltm = last_tree_upto(pcells, x, n)
            pd.append(sum(1 for h in range(1, x + 1)
                          if (ltm >> (h * n + 0)) & 1))
        self.pd = tuple(pd)


_TREES: dict[int, list] = {}
_TREES_BY_STR: dict[int, dict] = {}


def trees_of(n):
    if n not in _TREES:
        recs = [TreeRec(t, n) for t in gen_labeled(0, n - 1)]
        _TREES[n] = recs
        _TREES_BY_STR[n] = {r.s: r for r in recs}
    return _TREES[n]


# ------------------------------------------------------------- metrics

def e_prefix(b):
    n = len(b)
    e = [b[0]] * n
    cur = b[0]
    for x in range(n):
        if x >= 1:
            cur = max(cur, b[x] - x + 1)
        e[x] = cur
    return e


def tree_metrics(rec, o, e, H):
    """K, R, pi, p_H, tight по готовым outputs o и prefix arrivals e."""
    E = max(o)
    K = E - H
    r = [e[x] + rec.pd[x] - H for x in range(len(e))]
    R = max(0, max(r))
    return {"E": E, "K": K, "R": R, "r": r,
            "pi": rec.B + R, "p_H": rec.B + max(K, 0),
            "tight": R == K}


# ------------------------------------------------------ locked machinery

def comb_size(t):
    """k, если t == L_k (левый гребень на листьях 0..k), иначе None."""
    if isinstance(t, int):
        return t if t == 0 else None
    if isinstance(t[1], int):
        ck = comb_size(t[0])
        if ck is not None and t[1] == ck + 1:
            return ck + 1
    return None


def node_at(t, path):
    node = t
    for p in path:
        node = node[p]
    return node


def rebuild_at(t, path, new_sub):
    if not path:
        return new_sub
    if path[0] == 0:
        return (rebuild_at(t[0], path[1:], new_sub), t[1])
    return (t[0], rebuild_at(t[1], path[1:], new_sub))


def span_contains(node, v):
    lo, hi = leaf_span(node)
    return lo <= v <= hi


def initial_comb(t):
    """(k, parent_path); parent_path is None если t сам гребень."""
    k = comb_size(t)
    if k is not None:
        return k, None
    path = []
    node = t
    while True:
        path.append(0)
        node = node[0]
        k = comb_size(node)
        if k is not None:
            return k, tuple(path[:-1])


def path_comb(t, v):
    """Все внутренние вершины на пути к v имеют листовой боковой
    ребёнок (path-comb вокруг v)."""
    node = t
    while not isinstance(node, int):
        l, r = node
        if span_contains(l, v):
            if not isinstance(r, int):
                return False
            node = l
        else:
            if not isinstance(l, int):
                return False
            node = r
    return True


def locked_info(t, v, n):
    """None, если дерево не locked; иначе сертификат.

    Предполагается untight tagged-дерево (проверяется снаружи)."""
    k, ppath = initial_comb(t)
    if ppath is None:
        return None                      # полный гребень (tight)
    P = node_at(t, ppath)
    Lk, R = P
    if isinstance(R, int):
        return None                      # не может случиться (максимальность)
    Bsub, C = R
    if not isinstance(Bsub, int):
        return None                      # применим safe lift -> не locked
    w = Bsub
    rec = {"k": k, "w": w, "parent_path": list(ppath),
           "C_str": labeled_str(C), "v": v,
           "w_is_k1": bool(w == k + 1),
           "v_in_Lk": bool(span_contains(Lk, v)),
           "v_in_C": bool(span_contains(C, v))}
    if not rec["v_in_C"]:
        return None                      # v == w: подъём сохраняет v
    # вращения внутри C, углубляющие v
    dC = labeled_depths(C)
    dv0 = dC[v]
    rots = []
    deepening = False
    for new_C, pos, drc, span in rotations_pos(C):
        dv = labeled_depths(new_C)[v] - dv0
        rots.append({"pos": list(pos), "dir": drc,
                     "span": list(span), "delta_depth_v": dv})
        if dv > 0:
            deepening = True
    rec["rotations_in_C"] = rots
    rec["no_deepening_rotation"] = bool(not deepening)
    rec["path_comb"] = bool(path_comb(C, v))
    rec["locked"] = bool(not deepening)
    rec["comb_rotation_agree"] = bool((not deepening) == rec["path_comb"])
    return rec


def direct_lift(t, ppath):
    """P=(L_k,(w,C)) -> ((L_k,w),C)."""
    P = node_at(t, ppath)
    Lk, (w, C) = P
    return rebuild_at(t, ppath, ((Lk, w), C))


# --------------------------------------------------------- repair scan

def aug_cells_doc(cmask_T, cmask_M, n):
    diff = cmask_M & ~cmask_T
    out = []
    for x in range(n):
        for y in range(x + 1):
            if (diff >> (x * n + y)) & 1:
                out.append((x, y))       # (row, source) — порядок документа
    return out


def domins_check(rows, b, cell):
    """cell = (row, source).  DomIns для соседней вставки (x, x-1)."""
    x, y = cell
    rec = {"cell": [x, y], "adjacent": bool(y == x - 1)}
    if y != x - 1 or x < 2:
        rec["domination"] = None
        return rec
    lev = levels_of(rows, b)
    Q = lev[x - 2][0]
    P = 1 + max(b[x], b[x - 1])
    rec.update({"Q": Q, "P": P,
                "bare_xm1": bool(rows[x - 1] == ((1 << (x - 1)) | 1)),
                "bare_x": bool(rows[x] == ((1 << x) | 1)),
                "domination": bool(Q >= P)})
    return rec


def insert_replay(rows, b, H, cell, proper_T, n):
    x, y = cell
    new = list(rows)
    new[x] |= 1 << y
    new = tuple(new)
    _, o_old = dr.eval_int(rows, b)
    _, o_new = dr.eval_int(new, b)
    cells = frozenset((u, v) for v, r in enumerate(new)
                      for u in range(v + 1) if (r >> u) & 1)
    S_old = sum(max(t - H, 0) for t in o_old)
    S_new = sum(max(t - H, 0) for t in o_new)
    return {"rows_after": [hex(r) for r in new],
            "outputs_after": list(o_new),
            "E_after": max(o_new),
            "S_before": S_old, "S_after": S_new,
            "dropped_rows": [i for i in range(n)
                             if o_old[i] > H and o_new[i] < o_old[i]],
            "tree_preserved": bool(dr.last_tree_mask(cells, n) == proper_T)}


def repair_analysis(wd, delays, b, H, C, q_v, rec, K):
    """Полный разбор exact K-repairs канонической базы rec."""
    n = len(b)
    B_T, cmask_T, proper = rec.B, rec.cmask, rec.proper
    found = []
    gmin = None
    for (cost, rows, cmask, ltm), d in zip(wd.nets, delays):
        if ltm != proper or (cmask & cmask_T) != cmask_T or d != H:
            continue
        g = cost - B_T
        if gmin is None or g < gmin:
            gmin = g
        if g <= K:
            _, o = dr.eval_int(rows, b)
            found.append({"gamma": g, "X": aug_cells_doc(cmask_T, cmask, n),
                          "rows": [hex(r) for r in rows],
                          "outputs": list(o)})
    res = {"gamma_min": gmin, "n_repair_le_K": len(found)}
    if gmin is not None and gmin < K:
        res["EXTRACTION_FAIL"] = True
        return res
    repairs = [f for f in found if f["gamma"] == K]
    res["n_repairs_K"] = len(repairs)
    if not repairs:
        res["no_K_repair"] = True
        return res
    sets = [frozenset(map(tuple, f["X"])) for f in repairs]
    common = set(sets[0]).intersection(*sets[1:]) if sets else set()
    res["common_cells"] = sorted([list(c) for c in common])
    # кросс-чек подмножествами при K <= 3
    if K <= 3:
        net_by_mask = {}
        for (cost, rows, cmask, ltm), d in zip(wd.nets, delays):
            net_by_mask[cmask] = (cost, rows, ltm, d)
        missing = [(u, v) for v in range(n) for u in range(1, v)
                   if not (rec.rows[v] >> u) & 1]
        sub_sets = set()
        for sub in combinations(missing, K):
            cm = cmask_T | dr.cells_mask(list(sub), n)
            hit = net_by_mask.get(cm)
            if hit is None:
                continue
            cost, rows, ltm, d = hit
            if ltm == proper and d == H and cost - B_T == K:
                # missing хранит (source, row); в sets — (row, source)
                sub_sets.add(frozenset((v, u) for (u, v) in sub))
        res["subset_crosscheck"] = bool(
            sub_sets == set(sets))
        res["n_missing_cells"] = len(missing)
    # разбор общих ячеек
    cuts = []
    for c in sorted(common):
        dc = domins_check(rec.rows, b, c)
        ir = insert_replay(rec.rows, b, H, c, proper, n)
        residuals = []
        for f, s in zip(repairs, sets):
            if c in s:
                residuals.append({"residual": sorted(
                    [list(cc) for cc in (s - {c})]),
                    "rows": f["rows"], "outputs": f["outputs"]})
        cuts.append({"cut": dc, "insert": ir,
                     "n_completions": len(residuals),
                     "residuals": residuals})
    res["cuts"] = cuts
    # флаги
    res["flag_no_common"] = bool(not common)
    res["flag_common_outside_domins"] = bool(
        common and all(not domins_check(rec.rows, b, c).get("domination")
                       for c in common))
    inter_all_pairs = True
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            if not (sets[i] & sets[j]):
                inter_all_pairs = False
    res["flag_disjoint_repairs"] = bool(not inter_all_pairs)
    res["repairs"] = repairs
    return res


# ------------------------------------------------------------- profile

def scan_profile(b):
    b = tuple(int(x) for x in b)
    n = len(b)
    wd = dr.width_data(n)
    trees = trees_of(n)
    f = 2 * n - 2 + dr.e_min(b)
    h_lo = max(b) + 1
    h_hi = f - (n - 1)
    stats = Counter()
    locked_records = []
    cut_records = []
    anomalies = []
    if h_lo > h_hi:
        return stats, locked_records, cut_records, anomalies, b
    outs = [dr.eval_int(rec.rows, b)[1] for rec in trees]
    delays = [max(dr.eval_int(rows, b)[1]) for _, rows, _, _ in wd.nets]
    s_by_delay = {}
    for (cost, _, _, _), d in zip(wd.nets, delays):
        if d not in s_by_delay or cost < s_by_delay[d]:
            s_by_delay[d] = cost
    e = e_prefix(b)
    stats["profiles"] = 1
    for H in range(h_lo, h_hi + 1):
        C = f - H
        zd = [i for i, rec in enumerate(trees)
              if rec.B == C and max(outs[i]) == H]
        zonal_tree = bool(zd)
        s_net = s_by_delay.get(H)
        zonal_net = bool(s_net is not None and s_net == C)
        if zonal_tree != zonal_net:
            anomalies.append({"type": "zone_mismatch", "b": list(b),
                              "H": H, "C": C,
                              "zonal_tree": zonal_tree,
                              "s_net": s_net})
        if not zonal_tree:
            stats["nonzonal_H"] += 1
            continue
        stats["zonal_H"] += 1
        zd_witness = trees[zd[0]]
        for v in range(n):
            stats["classes"] += 1
            tagged = [i for i, rec in enumerate(trees)
                      if outs[i][-1] == H and b[v] + rec.depths[v] == H]
            if not tagged:
                stats["no_tagged"] += 1
                continue
            metr = {}
            q = None
            for i in tagged:
                m = tree_metrics(trees[i], outs[i], e, H)
                metr[i] = m
                p = m["p_H"]
                if q is None or p < q:
                    q = p
            mins = [i for i in tagged if metr[i]["p_H"] == q]
            if q <= C:
                stats["inactive"] += 1
                active = False
            else:
                stats["active"] += 1
                stats[f"rho_{q - C}"] += 1
                active = True
            rho = q - C
            # ---------------- LockedRho ----------------
            for i in tagged:
                m = metr[i]
                if m["tight"]:
                    continue
                rec = trees[i]
                li = locked_info(rec.t, v, n)
                if li is None:
                    continue
                if not li["comb_rotation_agree"]:
                    anomalies.append({"type": "comb_rotation_mismatch",
                                      "b": list(b), "H": H, "v": v,
                                      "tree": rec.s})
                if li["v_in_Lk"]:
                    anomalies.append({"type": "v_in_Lk_lemma43",
                                      "b": list(b), "H": H, "v": v,
                                      "tree": rec.s})
                if not li["locked"]:
                    continue
                stats["locked_active" if active else "locked_inactive"] += 1
                if not active:
                    continue
                # полная запись только для активных классов
                U = direct_lift(rec.t, li["parent_path"])
                urec = _TREES_BY_STR[n].get(labeled_str(U))
                if urec is None:
                    urec = TreeRec(U, n)
                    _TREES_BY_STR[n][urec.s] = urec
                o_U = dr.eval_int(urec.rows, b)[1]
                m_U = tree_metrics(urec, o_U, e, H)
                delta = rec.B - C
                under = m["pi"] < q
                q_le_piU = q <= m_U["pi"]
                arith_ok = None
                if under:
                    arith_ok = bool(rho > delta + m["R"]
                                    and delta + m["R"] >= m["K"]
                                    and rho >= 2)
                    if not arith_ok:
                        anomalies.append({"type": "arith_FAIL",
                                          "b": list(b), "H": H, "v": v,
                                          "tree": rec.s})
                if not q_le_piU:
                    stats["q_gt_piU"] += 1
                if under:
                    stats["underbudget"] += 1
                locked_records.append({
                    "b": list(b), "H": H, "v": v, "C": C, "q_v": q,
                    "rho": rho, "active": True,
                    "T": {"tree": rec.s, "rows": [hex(r) for r in rec.rows],
                          "depths": list(rec.depths),
                          "outputs": list(outs[i]),
                          "B": rec.B, "K": m["K"], "R": m["R"],
                          "pi": m["pi"], "p_H": m["p_H"],
                          "delta": delta, "Phi": m["K"] - m["R"],
                          "excess_rows": [x for x in range(n)
                                          if outs[i][x] > H]},
                    "locked_witness": li,
                    "U": {"tree": urec.s,
                          "rows": [hex(r) for r in urec.rows],
                          "depths": list(urec.depths),
                          "outputs": list(o_U),
                          "B": urec.B, "K": m_U["K"], "R": m_U["R"],
                          "pi": m_U["pi"], "p_H": m_U["p_H"],
                          "delta": urec.B - C,
                          "bv_dv": b[v] + urec.depths[v]},
                    "checks": {"underbudget": bool(under),
                               "q_le_piU": bool(q_le_piU),
                               "arith_ok": arith_ok,
                               "bv_dU_Hminus1": bool(
                                   b[v] + urec.depths[v] == H - 1)},
                    "zd_witness": {"tree": zd_witness.s,
                                   "rows": [hex(r)
                                            for r in zd_witness.rows]},
                    "minimizer": {"tree": trees[mins[0]].s,
                                  "rows": [hex(r)
                                           for r in trees[mins[0]].rows],
                                  "outputs": list(outs[mins[0]])},
                })
            # ---------------- SharedCutRepair ----------------
            if not (active and rho >= 2):
                continue
            for i in mins:
                m = metr[i]
                if not m["tight"]:
                    continue
                stats["tight_min_rho2"] += 1
                rec = trees[i]
                o = outs[i]
                excess = [x for x in range(n) if o[x] > H]
                if not excess:
                    continue
                E = m["E"]
                mx = min(x for x in range(n) if o[x] == E)
                W_lo = mx - m["K"] + 1
                early = [x for x in excess if x < W_lo]
                if not early:
                    continue
                stats["early_excess"] += 1
                ra = repair_analysis(wd, delays, b, H, C, q, rec, m["K"])
                if ra.get("EXTRACTION_FAIL"):
                    anomalies.append({"type": "extraction_FAIL",
                                      "b": list(b), "H": H, "v": v,
                                      "tree": rec.s})
                if ra.get("subset_crosscheck") is False:
                    anomalies.append({"type": "subset_crosscheck_FAIL",
                                      "b": list(b), "H": H, "v": v,
                                      "tree": rec.s})
                cut_records.append({
                    "b": list(b), "H": H, "v": v, "C": C, "q_v": q,
                    "rho": rho, "K": m["K"], "R": m["R"], "B": rec.B,
                    "tree": rec.s,
                    "rows": [hex(r) for r in rec.rows],
                    "depths": list(rec.depths),
                    "outputs": list(o),
                    "excess_rows": excess, "first_excess": excess[0],
                    "m": mx, "W_lo": W_lo, "early_rows": early,
                    "analysis": ra,
                })
    return stats, locked_records, cut_records, anomalies, b


def worker(b):
    return scan_profile(b)


# ------------------------------------------------------------ selftest

def selftest():
    n = 7
    trees = trees_of(n)
    by_rows = {tuple(r.rows): r for r in trees}
    # pd sanity: pd[n-1] == depths[0], B_T(x) = 2x - pd[x] = стоимость
    # строчного префикса
    for rec in trees:
        assert rec.pd[n - 1] == rec.depths[0], rec.s
        for x in range(n):
            cost_pref = sum(r.bit_count() - 1 for r in rec.rows[:x + 1])
            assert cost_pref == 2 * x - rec.pd[x], (rec.s, x)
    # пример 6.86
    b = (2, 0, 0, 0, 0, 0, 0)
    H, v = 4, 6
    C = 2 * n - 2 + dr.e_min(b) - H
    assert C == 10
    rec = by_rows[(1, 3, 5, 9, 25, 33, 109)]
    o = dr.eval_int(rec.rows, b)[1]
    assert list(o) == [2, 3, 4, 5, 5, 6, 4]
    e = e_prefix(b)
    m = tree_metrics(rec, o, e, H)
    assert (m["K"], m["R"], m["tight"]) == (2, 2, True), m
    # q_v = 12 и T — минимизатор
    stats, locked, cuts, anom, _ = scan_profile(b)
    assert not anom, anom
    assert stats["zonal_H"] >= 1
    mine = [c for c in cuts if c["H"] == H and c["v"] == v]
    assert len(mine) == 1, len(mine)
    c0 = mine[0]
    assert c0["q_v"] == 12 and c0["rho"] == 2 and c0["K"] == 2
    assert c0["m"] == 5 and c0["W_lo"] == 4 and c0["early_rows"] == [3]
    reps = sorted(tuple(map(tuple, f["X"]))
                  for f in c0["analysis"]["repairs"])
    assert reps == [((2, 1), (4, 1)), ((2, 1), (5, 3))], reps
    assert c0["analysis"]["common_cells"] == [[2, 1]]
    cut = c0["analysis"]["cuts"][0]
    assert cut["cut"]["domination"] is True
    assert cut["cut"]["Q"] == 2 and cut["cut"]["P"] == 1
    assert cut["insert"]["rows_after"] == [
        hex(r) for r in (1, 3, 7, 9, 25, 33, 109)]
    assert cut["insert"]["outputs_after"] == [2, 3, 3, 4, 4, 5, 4]
    assert cut["insert"]["tree_preserved"] is True
    assert cut["n_completions"] == 2
    assert c0["analysis"]["subset_crosscheck"] is True
    # locked-пример 6.83 (внезональный): T=((0,(1,2)),(3,(4,5)))
    t6 = ((0, (1, 2)), (3, (4, 5)))
    li = locked_info(t6, 2, 6)
    assert li is not None and li["locked"], li
    rec6 = {r.s: r for r in trees_of(6)}[labeled_str(t6)]
    o6 = dr.eval_int(rec6.rows, (0, 0, 0, 1, 0, 0))[1]
    m6 = tree_metrics(rec6, o6, e_prefix((0, 0, 0, 1, 0, 0)), 3)
    assert (rec6.B, m6["K"], m6["R"], m6["pi"], m6["p_H"]) == \
        (8, 1, 0, 8, 9), (rec6.B, m6)
    # direct lift примера 6.85: T=(((0,(0,0)),0),(0,(0,0)))
    t85 = (((0, (1, 2)), 3), (4, (5, 6)))
    li85 = locked_info(t85, 2, 6)
    assert li85 is not None and li85["locked"], li85
    U = direct_lift(t85, li85["parent_path"])
    assert labeled_str(U) == "((((0,0),0),0),(0,(0,0)))", labeled_str(U)
    print("selftest OK")


# ---------------------------------------------------------------- main

def run_slice(profiles, nproc, tag):
    t0 = time.time()
    tot = Counter()
    sub = Counter()          # агрегаты подсреза max(b) <= 2
    locked_all, cuts_all, anom_all = [], [], []
    done = 0
    with Pool(nproc) as pool:
        for stats, locked, cuts, anom, b in pool.imap_unordered(
                worker, profiles, chunksize=8):
            tot.update(stats)
            if max(b) <= 2:
                sub.update(stats)
            locked_all.extend(locked)
            cuts_all.extend(cuts)
            anom_all.extend(anom)
            done += 1
            if done % 1024 == 0:
                el = time.time() - t0
                print(f"[{tag}] {done}/{len(profiles)} "
                      f"({el:.0f}s, ~{el / done * (len(profiles) - done):.0f}s left) "
                      f"active={tot['active']} locked={len(locked_all)} "
                      f"cuts={len(cuts_all)} anom={len(anom_all)}",
                      flush=True)
    el = time.time() - t0
    print(f"[{tag}] done {done} profiles in {el:.0f}s: "
          f"zonal_H={tot['zonal_H']} classes={tot['classes']} "
          f"active={tot['active']} locked_active={tot['locked_active']} "
          f"locked_inactive={tot['locked_inactive']} "
          f"underbudget={tot['underbudget']} q_gt_piU={tot['q_gt_piU']} "
          f"tight_min_rho2={tot['tight_min_rho2']} "
          f"early={tot['early_excess']} anomalies={len(anom_all)}",
          flush=True)
    return tot, sub, locked_all, cuts_all, anom_all, el


def main():
    selftest()
    nproc = 12
    # ---- регрессия N=6, b in {0,1,2}: 280 untight locked, 0 активных
    prof6 = list(product((0, 1, 2), repeat=6))
    tot6, _, l6, c6, a6, el6 = run_slice(prof6, nproc, "N6")
    print(f"[N6] locked total={tot6['locked_active'] + tot6['locked_inactive']} "
          f"(ожидалось 280), active={tot6['locked_active']} (ожидалось 0)",
          flush=True)
    # ---- основной срез N=7, b in {0,1,2,3}
    prof7 = list(product((0, 1, 2, 3), repeat=7))
    tot7, sub7, l7, c7, a7, el7 = run_slice(prof7, nproc, "N7")
    # ---- подсрез b in {0,1,2}: сверка с опубликованными числами 6.85
    exp = {"zonal_H": 7985, "active": 13857,
           "rho_1": 4962, "rho_2": 3748, "rho_3": 2870,
           "rho_4": 1606, "rho_5": 671}
    print("[N7-sub012] сверка с 6.85:", flush=True)
    for key, want in exp.items():
        got = sub7[key]
        print(f"  {key}: got={got} want={want} "
              f"{'OK' if got == want else 'MISMATCH'}", flush=True)
    sub_locked = [r for r in l7 if max(r["b"]) <= 2]
    rho_dist = Counter(r["rho"] for r in sub_locked)
    print(f"  active locked: got={len(sub_locked)} want=115 "
          f"{'OK' if len(sub_locked) == 115 else 'MISMATCH'}; "
          f"rho dist={dict(sorted(rho_dist.items()))} (все должны быть 1); "
          f"underbudget={sub7['underbudget']} (want 0); "
          f"q_gt_piU={sub7['q_gt_piU']} (want 0)", flush=True)
    # ---- запись
    raw = OUT / "dr_locked_rho_raw.jsonl"
    with raw.open("w") as fh:
        for r in sorted(l7, key=lambda r: (r["b"], r["H"], r["v"],
                                           r["T"]["tree"])):
            fh.write(json.dumps(r) + "\n")
    sha = hashlib.sha256(raw.read_bytes()).hexdigest()
    inter = [r for r in l7 if r["rho"] >= 2]
    with (OUT / "dr_locked_rho.jsonl").open("w") as fh:
        for r in sorted(inter, key=lambda r: (r["rho"], r["b"], r["H"],
                                              r["v"])):
            fh.write(json.dumps(r) + "\n")
    with (OUT / "dr_shared_cut.jsonl").open("w") as fh:
        for r in sorted(c7, key=lambda r: (r["K"], r["b"], r["H"], r["v"])):
            fh.write(json.dumps(r) + "\n")
    with (OUT / "dr_locked_shared_anomalies.jsonl").open("w") as fh:
        for r in a7 + a6:
            fh.write(json.dumps(r) + "\n")
    summary = {
        "N7_full": dict(tot7), "N7_sub012": dict(sub7), "N6": dict(tot6),
        "locked_raw_sha256": sha,
        "locked_active_total": len(l7),
        "locked_rho_ge2": len(inter),
        "cut_records": len(c7),
        "anomalies": len(a7) + len(a6),
        "elapsed_N6_s": round(el6, 1), "elapsed_N7_s": round(el7, 1),
    }
    (OUT / "dr_locked_shared_summary.json").write_text(
        json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
