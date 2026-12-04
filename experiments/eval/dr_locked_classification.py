"""Верификация locked-классификации (задание: два предсказания).

Корпус: N=2..7, b in {0..3}^N, все зональные H, все singleton v, все
untight tagged locked-деревья (включая неактивные классы).

Предсказание 1: k>=1 или |C_sub|>=3  =>  q_v = C (bound), и существует
zero-defect tagged-свидетель W: B_W=C, D_W=E_W=H, b_v+d_W(v)=H,
восстановленный НЕЗАВИСИМЫМ r=0-recovery (build_witness_k, chi={v}).
Записываются: начальный left-comb W, глубина v, next-source цепь,
отношение W к zero-defect деревьям класса и к locked-дереву T
(rotation distance, общие ячейки).

Предсказание 2: k=0, C_sub in {лист, cherry}, q_v>C  =>  q_v=C+1 и
существует packed-свидетель W: B_W=C+1, D_W=E_W=H (K_W=0),
b_v+d_W(v)=H.  Pivot-описание: T -> U=direct_lift (one-deficiency:
b_v+d_U(v)=H-1) -> W одним вращением, углубляющим v; rows, validity,
outputs всех трёх.

Контроль: q_v пересчитывается полным проходом; B,K,R,D,E по
tree_metrics; locked-условия заново; raw replay всех W.  При
нарушении — полный сертификат.

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_locked_classification.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, deque
from itertools import product
from multiprocessing import Pool
from pathlib import Path

ROOT = Path("/home/work/DSE/fronts")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments/eval"))

import dr_core as dr
from fronts.cellmap.model import check_validity
from dr_locked_shared_scan import (TreeRec, trees_of, e_prefix, tree_metrics,
                                   locked_info, direct_lift, initial_comb,
                                   node_at, leaf_span, labeled_str,
                                   _TREES_BY_STR)
from dr_rotutil import rotations_pos
from dr_promotion_unitorder import tree_from_rows
from r1_witness_dp import build_witness_k

OUT = ROOT / "experiments/eval/intermediate_pilot"

_ADJ: dict[int, dict] = {}


def rot_adj(n):
    """Граф вращений на labeled-строках деревьев ширины n."""
    if n not in _ADJ:
        adj = {}
        for rec in trees_of(n):
            adj[rec.s] = [labeled_str(nt) for nt, _, _, _ in
                          rotations_pos(rec.t)]
        _ADJ[n] = adj
    return _ADJ[n]


def rot_dist(s1, s2, n):
    if s1 == s2:
        return 0
    adj = rot_adj(n)
    seen = {s1}
    dq = deque([(s1, 0)])
    while dq:
        s, d = dq.popleft()
        for t in adj[s]:
            if t == s2:
                return d + 1
            if t not in seen:
                seen.add(t)
                dq.append((t, d + 1))
    return None


def path_intervals(t, v):
    """Интервалы узлов на пути от корня к листу v."""
    intervals = []

    def rec(node, lo, hi):
        intervals.append((lo, hi))
        if isinstance(node, int):
            return
        l, r = node
        k = leaf_span(r)[0]
        if lo <= v <= k - 1:
            rec(l, lo, k - 1)
        else:
            rec(r, k, hi)

    rec(t, 0, _n_of(t) - 1)
    return intervals


def _n_of(t):
    if isinstance(t, int):
        return t + 1
    return _n_of(t[1])


def path_cells(t, v, n):
    """Canonical ячейки (l, r) пути v->корень с l>0 (next-source chain)."""
    out = []
    for (lo, hi) in path_intervals(t, v):
        if lo > 0 and lo != hi:
            out.append((lo, hi))
    return out


def tree_facts(rec, b, e, H, v):
    o = dr.eval_int(rec.rows, b)[1]
    m = tree_metrics(rec, o, e, H)
    return {"tree": rec.s, "rows": [hex(r) for r in rec.rows],
            "B": rec.B, "D": o[-1], "E": max(o), "K": m["K"],
            "R": m["R"], "tight": m["tight"], "bv_dv": b[v] + rec.depths[v],
            "depths_v": rec.depths[v], "outputs": list(o)}


def scan_profile(b):
    b = tuple(int(x) for x in b)
    n = len(b)
    trees = trees_of(n)
    outs = [dr.eval_int(rec.rows, b)[1] for rec in trees]
    e = e_prefix(b)
    f = 2 * n - 2 + e[-1]
    h_lo, h_hi = max(b) + 1, f - (n - 1)
    records, violations = [], []
    if h_lo > h_hi:
        return records, violations
    wcache: dict[tuple, object] = {}
    for H in range(h_lo, h_hi + 1):
        C = f - H
        zd = [i for i, rec in enumerate(trees)
              if rec.B == C and max(outs[i]) == H]
        if not zd:
            continue
        for v in range(n):
            tagged = [i for i, rec in enumerate(trees)
                      if outs[i][-1] == H and b[v] + rec.depths[v] == H]
            if not tagged:
                continue
            metr = {i: tree_metrics(trees[i], outs[i], e, H) for i in tagged}
            q = min(metr[i]["p_H"] for i in tagged)
            active = q > C
            locked_here = []
            for i in tagged:
                if metr[i]["tight"]:
                    continue
                li = locked_info(trees[i].t, v, n)
                if li is None or not li["locked"]:
                    continue
                locked_here.append((i, li))
            if not locked_here:
                continue
            for i, li in locked_here:
                rec = trees[i]
                k = li["k"]
                P = node_at(rec.t, tuple(li["parent_path"]))
                Csub = P[1][1]
                lo_c, hi_c = leaf_span(Csub)
                csize = hi_c - lo_c + 1
                pred = 1 if (k >= 1 or csize >= 3) else \
                    (2 if active else 0)
                recd = {"b": list(b), "H": H, "v": v, "C": C, "q_v": q,
                        "rho": q - C, "active": bool(active),
                        "T": tree_facts(rec, b, e, H, v),
                        "locked": {"k": k, "w": li["w"],
                                   "C_size": csize,
                                   "C_str": li["C_str"],
                                   "path_comb": li["path_comb"]},
                        "pred": pred}
                checks = {}
                obs = {}
                if pred == 1:
                    checks["q_eq_C"] = bool(q == C)
                    # независимый r=0 recovery (кэш на класс)
                    key = (H, v)
                    if key not in wcache:
                        w = build_witness_k(b, 1 << v, H, 0, 0, 0)
                        wcache[key] = w
                    w = wcache[key]
                    enum_w = [j for j in tagged
                              if trees[j].B == C and max(outs[j]) == H]
                    checks["enum_tagged_zd_exists"] = bool(enum_w)
                    if w is None:
                        checks["dp_found"] = False
                        violations.append({**recd, "why": "dp_none",
                                           "enum": len(enum_w)})
                        recd["checks"] = checks
                        records.append(recd)
                        continue
                    checks["dp_found"] = True
                    rows_W = tuple(w["rows"])
                    t_W = tree_from_rows(rows_W, n)
                    rec_W = TreeRec(t_W, n)
                    checks["roundtrip"] = bool(rec_W.rows == rows_W)
                    wf = tree_facts(rec_W, b, e, H, v)
                    checks["W_B"] = bool(rec_W.B == C)
                    checks["W_D"] = bool(wf["D"] == H)
                    checks["W_E"] = bool(wf["E"] == H)
                    checks["W_tagged"] = bool(wf["bv_dv"] == H)
                    okv, _ = check_validity(rows_W, n)
                    checks["W_valid"] = bool(okv)
                    checks["dp_enum_agree"] = bool(bool(enum_w) ==
                                                   (w is not None))
                    obs = {}
                    kW, _ = initial_comb(t_W)
                    S0 = trees[zd[0]]
                    recd["W"] = {**wf, "comb_k": kW,
                                 "path_intervals":
                                     [list(p) for p in
                                      path_intervals(t_W, v)],
                                 "path_cells":
                                     [list(p) for p in path_cells(t_W, v, n)],
                                 "last_row_srcs":
                                     [y for y in range(n)
                                      if (rows_W[-1] >> y) & 1],
                                 "source": "dp_r0"}
                    recd["rel"] = {
                        "W_in_zd": bool(any(trees[j].s == rec_W.s
                                            for j in zd)),
                        "n_zd": len(zd),
                        "rot_W_S0": rot_dist(rec_W.s, S0.s, n),
                        "common_W_S0": len(set(
                            (y, x) for x, r in enumerate(rec_W.rows)
                            for y in range(x + 1) if (r >> y) & 1) &
                            set((y, x) for x, r in enumerate(S0.rows)
                                for y in range(x + 1) if (r >> y) & 1)),
                        "rot_W_T": rot_dist(rec_W.s, rec.s, n),
                        "d_T_v": rec.depths[v],
                        "d_W_v": rec_W.depths[v],
                        "B_T": rec.B}
                elif pred == 2:
                    checks["q_eq_C1"] = bool(q == C + 1)
                    obs = {}
                    # packed W: независимый фильтр по всем деревьям
                    cand = [j for j in range(len(trees))
                            if trees[j].B == C + 1
                            and outs[j][-1] == H and max(outs[j]) == H
                            and b[v] + trees[j].depths[v] == H]
                    checks["packed_exists"] = bool(cand)
                    # U = direct_lift
                    U = direct_lift(rec.t, tuple(li["parent_path"]))
                    urec = TreeRec(U, n)
                    uf = tree_facts(urec, b, e, H, v)
                    obs["U_one_deficient"] = bool(uf["bv_dv"] == H - 1)
                    oku, _ = check_validity(urec.rows, n)
                    obs["U_valid"] = bool(oku)
                    recd["U"] = uf
                    if cand:
                        # W, достижимый из U одним вращением, углубляющим v
                        rots = rotations_pos(U)
                        rot_hit = None
                        for nt, pos, drc, span in rots:
                            if labeled_str(nt) in \
                                    {trees[j].s for j in cand}:
                                d_new = TreeRec(nt, n).depths[v]
                                if d_new > urec.depths[v]:
                                    rot_hit = {"pos": list(pos), "dir": drc,
                                               "span": list(span),
                                               "W": labeled_str(nt)}
                                    break
                        obs["W_from_U_rotation"] = bool(rot_hit)
                        jW = next((j for j in cand
                                   if rot_hit and trees[j].s ==
                                   rot_hit["W"]), cand[0])
                        rec_W = trees[jW]
                        wf = tree_facts(rec_W, b, e, H, v)
                        okw, _ = check_validity(rec_W.rows, n)
                        checks["W_valid"] = bool(okw)
                        checks["W_K0"] = bool(wf["K"] == 0)
                        o_T = outs[i]
                        o_W = outs[jW]
                        obs["dom_le_T"] = bool(all(
                            o_W[x] <= o_T[x] for x in range(n)))
                        recd["W"] = {**wf, "n_candidates": len(cand),
                                     "rotation_from_U": rot_hit,
                                     "path_cells":
                                         [list(p) for p in
                                          path_cells(rec_W.t, v, n)]}
                    recd["pivot"] = {"T_rows": recd["T"]["rows"],
                                     "U_rows": uf["rows"],
                                     "U_outputs": uf["outputs"],
                                     "U_B": uf["B"],
                                     "U_bv_dv": uf["bv_dv"]}
                else:
                    obs = {}
                recd["checks"] = checks
                recd["obs"] = obs
                if not all(checks.values()):
                    violations.append(recd)
                records.append(recd)
    return records, violations


def main():
    t0 = time.time()
    all_recs, all_viol = [], []
    tot = Counter()
    for n in range(2, 8):
        profs = list(product((0, 1, 2, 3), repeat=n))
        with Pool(12) as pool:
            for recs, viol in pool.imap_unordered(scan_profile, profs,
                                                  chunksize=8):
                all_recs.extend(recs)
                all_viol.extend(viol)
        print(f"N={n}: locked={len(all_recs)} viol={len(all_viol)} "
              f"({time.time() - t0:.0f}s)", flush=True)
    for r in all_recs:
        tot[f"pred{r['pred']}"] += 1
        tot[f"pred{r['pred']}_k{r['locked']['k']}"] += 1
        tot[f"pred{r['pred']}_C{r['locked']['C_size']}"] += 1
        if r["pred"] == 1:
            tot["pred1_active!"] += int(r["active"])
            if "W" in r:
                tot["pred1_W_ok"] += int(all(r["checks"].values()))
        if r["pred"] == 2:
            tot["pred2_rho1"] += int(r["rho"] == 1)
    summary = {"locked_total": len(all_recs), "violations": len(all_viol),
               "stats": dict(tot), "elapsed_s": round(time.time() - t0, 1)}
    with (OUT / "dr_locked_classification.jsonl").open("w") as fh:
        for r in all_recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (OUT / "dr_locked_classification_violations.jsonl").open("w") as fh:
        for r in all_viol:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT / "dr_locked_classification_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()