"""Задание: классификация tight q_v-минимизаторов по prefix- и
interface-барьерам (шов после корригендума леммы 79).

Корпус: N = 2..7, b in {0,1,2,3}^N, все зональные H (есть zero-defect
дерево), активные классы (q_v > C) с хотя бы одним K>0 минимизатором.
Только ordered trees и canonical prefix-деревья; никакого перебора
augmentation-subsets и сетей N>=8.

Для каждого tight минимизатора T (R_T == K_T):
  ell  = последний x с r_T(x) = R_T,  r_T(x) = e_min(b_{0..x}) + d_{T,[x]}(0) - H
  P    перебором canonical prefix-деревьев на 0..ell:
       B_P == f(b_{0..ell}) - H,  D_P == E_P == H,   f = 2x + e_min
  Y = P + T_suffix; независимые проверки: validity по raw rows,
       size(Y) == q_v, cap E(Y,b) == H, tagged replay E(Y,b+e_v) == H+1.
  D_eq(b_{0..ell}) = f - C_max (fronts.thresholds.d_eq);
  проверка эквивалентности  aligned exists <=> D_eq <= H.

Статусы минимизатора: NO_ALIGNED_PREFIX / PREFIX_EXISTS_NO_INTERFACE /
COMPATIBLE / NOT_TIGHT / UNKNOWN.  Статусы класса: CLASS_PAIR_FOUND /
CLASS_NO_ALIGNED_PAIR / CLASS_UNKNOWN.

Контроль: каждый выдаваемый свидетель перепроверяется с нуля по raw
rows (q_v пересчитан полным проходом по деревьям, ell — независимым
вычислением pd из raw rows, размер префикса по f = 2x + e_min, splice
размера ровно q_v, validity + оба replay).

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_prefix_interface.py [Nmax]
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from itertools import product
from multiprocessing import Pool
from pathlib import Path

ROOT = Path("/home/work/DSE/fronts")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments/eval"))

import dr_core as dr
import fronts.thresholds as th
from fronts.cellmap.model import check_validity
from dr_locked_shared_scan import TreeRec, trees_of, e_prefix, last_tree_upto
from dr_promotion_unitorder import tree_from_rows

OUT = ROOT / "experiments/eval/intermediate_pilot"

_DEQ_CACHE: dict[tuple, object] = {}


def deq_of(bp: tuple):
    if bp not in _DEQ_CACHE:
        _DEQ_CACHE[bp] = th.d_eq(bp)
    return _DEQ_CACHE[bp]


def missing_companions(rows, n, ell):
    """Все недостающие companion-ячейки (z-1, y); crossing <=> z-1 <= ell."""
    out = []
    for x in range(1, n):
        srcs = [y for y in range(x + 1) if (rows[x] >> y) & 1]
        for i in range(len(srcs) - 1):
            y, z = srcs[i], srcs[i + 1]
            if z - 1 > y and not ((rows[z - 1] >> y) & 1):
                out.append({"missing": [z - 1, y], "demanded_by": [x, y, z],
                            "crossing": bool(z - 1 <= ell)})
    return out


def pd_from_rows(rows, x, n):
    """d_{T,[x]}(0) по raw rows (независимый путь, без TreeRec)."""
    pcells = set()
    for y in range(x + 1):
        pcells.add((0, y))
        pcells.add((y, y))
    for v in range(x + 1):
        for u in range(v + 1):
            if (rows[v] >> u) & 1:
                pcells.add((u, v))
    ltm = last_tree_upto(pcells, x, n)
    return sum(1 for h in range(1, x + 1) if (ltm >> (h * n + 0)) & 1)


def process_minimizer(rec, o, b, H, v, q, n, e, pouts_of):
    """Классификация одного tight минимизатора.  Возвращает запись."""
    E = max(o)
    K = E - H
    r = [e[x] + rec.pd[x] - H for x in range(n)]
    R = max(r)                      # r[-1] = 0, поэтому R >= 0
    base = {"T_rows": [hex(rr) for rr in rec.rows], "T_tree": rec.s,
            "B_T": rec.B, "K_T": K, "R_T": R}
    if R != K:
        base["status"] = "NOT_TIGHT"
        return base
    ell = max(x for x in range(n) if r[x] == R)
    bp = b[:ell + 1]
    fp = 2 * ell + e[ell]           # f(b_{0..ell}) = 2x + e_min
    precs = trees_of(ell + 1)
    pouts = pouts_of(ell + 1)
    Ps = [j for j, prec in enumerate(precs)
          if prec.B == fp - H and pouts[j][-1] == H and max(pouts[j]) == H]
    deq = deq_of(bp)
    base.update({"ell": ell, "prefix_profile": list(bp),
                 "f_prefix": fp, "B_prefix_required": fp - H,
                 "D_eq_prefix": str(deq),
                 "D_eq_le_H": bool(deq <= H),
                 "aligned_prefix_count": len(Ps),
                 "eq_agrees": bool(bool(Ps) == (deq <= H))})
    if not Ps:
        base["status"] = "NO_ALIGNED_PREFIX"
        return base
    cands = []
    n_compat = 0
    first_ok = None
    for j in Ps:
        P = precs[j]
        Y = tuple(P.rows) + tuple(rec.rows[ell + 1:])
        sizeY = sum(rr.bit_count() - 1 for rr in Y)
        ok, _msg = check_validity(Y, n)
        ent = {"P_rows": [hex(rr) for rr in P.rows], "size_Y": sizeY,
               "size_ok": bool(sizeY == q)}
        if not ok:
            ent["reason"] = "INVALID"
            ent["missing"] = missing_companions(Y, n, ell)
        else:
            _, oy = dr.eval_int(Y, b)
            bpy = tuple(b[i] + (1 if i == v else 0) for i in range(n))
            _, oy2 = dr.eval_int(Y, bpy)
            cap = bool(max(oy) == H)
            tag = bool(max(oy2) == H + 1)
            ent.update({"outputs_Y": list(oy), "outputs_Y_tagged": list(oy2),
                        "cap": cap, "tagged": tag})
            if cap and tag and sizeY == q:
                ent["reason"] = "OK"
                n_compat += 1
                if first_ok is None:
                    first_ok = (P, Y, oy, oy2)
            else:
                ent["reason"] = "+".join(
                    ([""] if sizeY == q else ["SIZE"]) +
                    [nm for nm, bad in (("CAP", not cap), ("TAGGED", not tag))
                     if bad])
        cands.append(ent)
    base["candidates"] = cands
    if n_compat:
        P, Y, oy, oy2 = first_ok
        base["status"] = "COMPATIBLE"
        base["n_compatible"] = n_compat
        base["P_rows"] = [hex(rr) for rr in P.rows]
        base["Y_rows"] = [hex(rr) for rr in Y]
        base["outputs_Y"] = list(oy)
        base["outputs_Y_tagged"] = list(oy2)
    else:
        base["status"] = "PREFIX_EXISTS_NO_INTERFACE"
    return base


def control_verify(mrec, b, H, v, q, n):
    """Независимая перепроверка свидетеля с нуля по raw rows."""
    ctl = {}
    rows_T = tuple(int(hx, 16) for hx in mrec["T_rows"])
    t_back = tree_from_rows(rows_T, n)
    ctl["rows_match_tree"] = bool(
        TreeRec(t_back, n).rows == rows_T)
    o_T = dr.eval_int(rows_T, b)[1]
    B_T = sum(rr.bit_count() - 1 for rr in rows_T)
    e = e_prefix(b)
    pds = tuple(pd_from_rows(rows_T, x, n) for x in range(n))
    r = [e[x] + pds[x] - H for x in range(n)]
    R = max(r)
    K = max(o_T) - H
    ell = max(x for x in range(n) if r[x] == R)
    ctl["ell_is_last_max"] = bool(ell == mrec["ell"])
    ctl["tight_R_eq_K"] = bool(R == K == mrec["K_T"])
    ctl["B_T_ok"] = bool(B_T == mrec["B_T"])
    ctl["prefix_price_by_f"] = bool(
        mrec["B_prefix_required"] == 2 * ell + e[ell] - H)
    if mrec["status"] == "COMPATIBLE":
        rows_P = tuple(int(hx, 16) for hx in mrec["P_rows"])
        rows_Y = tuple(int(hx, 16) for hx in mrec["Y_rows"])
        ctl["splice_is_P_plus_suffix"] = bool(
            rows_Y == rows_P + rows_T[ell + 1:])
        ctl["size_Y_eq_q"] = bool(
            sum(rr.bit_count() - 1 for rr in rows_Y) == q)
        ok, _ = check_validity(rows_Y, n)
        _, oy = dr.eval_int(rows_Y, b)
        bpy = tuple(b[i] + (1 if i == v else 0) for i in range(n))
        _, oy2 = dr.eval_int(rows_Y, bpy)
        ctl["validity"] = bool(ok)
        ctl["cap_H"] = bool(max(oy) == H)
        ctl["tagged_H1"] = bool(max(oy2) == H + 1)
    return ctl


def scan_profile(b):
    b = tuple(int(x) for x in b)
    n = len(b)
    trees = trees_of(n)
    outs = [dr.eval_int(rec.rows, b)[1] for rec in trees]
    e = e_prefix(b)
    f = 2 * n - 2 + e[-1]
    h_lo, h_hi = max(b) + 1, f - (n - 1)
    stats = Counter()
    witnesses = []
    classes = []
    if h_lo > h_hi:
        return stats, witnesses, classes
    pouts_cache: dict[int, list] = {}

    def pouts_of(w):
        if w not in pouts_cache:
            bw = b[:w]
            pouts_cache[w] = [dr.eval_int(prec.rows, bw)[1]
                              for prec in trees_of(w)]
        return pouts_cache[w]

    for H in range(h_lo, h_hi + 1):
        C = f - H
        if not any(rec.B == C and max(o) == H
                   for rec, o in zip(trees, outs)):
            continue
        stats["zonal_H"] += 1
        for v in range(n):
            tagged = [i for i, rec in enumerate(trees)
                      if outs[i][-1] == H and b[v] + rec.depths[v] == H]
            if not tagged:
                continue
            p = {i: trees[i].B + (max(outs[i]) - H) for i in tagged}
            q = min(p.values())
            if q <= C:
                continue
            stats["active_classes"] += 1
            mins = [i for i in tagged if p[i] == q]
            if not any(max(outs[i]) - H > 0 for i in mins):
                stats["active_no_Kpos"] += 1
                continue
            stats["classes_Kpos"] += 1
            try:
                mrecs = [process_minimizer(trees[i], outs[i], b, H, v, q,
                                           n, e, pouts_of)
                         for i in mins]
            except (MemoryError, RecursionError) as exc:
                classes.append({"b": list(b), "H": H, "v": v, "C": C,
                                "q_v": q,
                                "class_status": "CLASS_UNKNOWN",
                                "error": repr(exc)})
                stats["CLASS_UNKNOWN"] += 1
                continue
            for m in mrecs:
                stats["min_" + m["status"]] += 1
                stats["min_%s_K%s" % (m["status"],
                                      "pos" if m["K_T"] > 0 else "zero")] += 1
                if "eq_agrees" in m and not m["eq_agrees"]:
                    stats["EQ_MISMATCH"] += 1
                if m["status"] == "PREFIX_EXISTS_NO_INTERFACE":
                    for cand in m["candidates"]:
                        stats["pent_reason_" + cand["reason"]] += 1
                        if cand["reason"] == "INVALID":
                            ncross = sum(1 for mm in cand["missing"]
                                         if mm["crossing"])
                            stats["pent_invalid_cross_%d" % ncross] += 1
            if any(m["status"] == "UNKNOWN" for m in mrecs):
                cstat = "CLASS_UNKNOWN"
            elif any(m["status"] == "COMPATIBLE" for m in mrecs):
                cstat = "CLASS_PAIR_FOUND"
            else:
                cstat = "CLASS_NO_ALIGNED_PAIR"
            stats[cstat] += 1
            crec = {"b": list(b), "H": H, "v": v, "C": C, "q_v": q,
                    "class_status": cstat,
                    "min_statuses": [m["status"] for m in mrecs],
                    "min_K": [m["K_T"] for m in mrecs]}
            classes.append(crec)
            # ---- свидетели ----
            sts = {m["status"] for m in mrecs}
            interesting = []
            if cstat == "CLASS_NO_ALIGNED_PAIR":
                interesting = mrecs
            elif "NO_ALIGNED_PREFIX" in sts:
                interesting = [m for m in mrecs
                               if m["status"] == "NO_ALIGNED_PREFIX"]
                if "COMPATIBLE" in sts:
                    for m in mrecs:
                        if m["status"] == "COMPATIBLE":
                            interesting.append(m)
            elif "PREFIX_EXISTS_NO_INTERFACE" in sts:
                interesting = [m for m in mrecs
                               if m["status"]
                               == "PREFIX_EXISTS_NO_INTERFACE"]
            for m in interesting:
                w = {"b": list(b), "H": H, "v": v, "C": C, "q_v": q,
                     "class_status": cstat, **m}
                w["control"] = control_verify(m, b, H, v, q, n)
                witnesses.append(w)
    return stats, witnesses, classes


def main():
    n_max = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    tot = Counter()
    all_wit, all_cls = [], []
    t0 = time.time()
    for n in range(2, n_max + 1):
        profs = list(product((0, 1, 2, 3), repeat=n))
        tn = time.time()
        with Pool(12) as pool:
            for i, (stats, wit, cls) in enumerate(
                    pool.imap_unordered(scan_profile, profs, chunksize=8)):
                tot.update(stats)
                all_wit.extend(wit)
                all_cls.extend(cls)
                if (i + 1) % 4096 == 0:
                    print(f"N={n} {i + 1}/{len(profs)} "
                          f"({time.time() - tn:.0f}s) "
                          f"classes={tot['classes_Kpos']} "
                          f"NAP={tot['min_NO_ALIGNED_PREFIX']} "
                          f"PENT={tot['min_PREFIX_EXISTS_NO_INTERFACE']} "
                          f"noPair={tot['CLASS_NO_ALIGNED_PAIR']}",
                          flush=True)
        print(f"N={n} done ({time.time() - tn:.0f}s): "
              f"classes={tot['classes_Kpos']} "
              f"NAP={tot['min_NO_ALIGNED_PREFIX']} "
              f"PENT={tot['min_PREFIX_EXISTS_NO_INTERFACE']} "
              f"COMPAT={tot['min_COMPATIBLE']} "
              f"noPair={tot['CLASS_NO_ALIGNED_PAIR']}", flush=True)

    # ---- регрессия: известный fixed-suffix контрпример 6.119 ----
    regr = [c for c in all_cls
            if c["b"] == [0, 0, 2, 0, 0, 0, 0] and c["H"] == 4
            and c["v"] == 5]
    regr_w = [w for w in all_wit
              if w["b"] == [0, 0, 2, 0, 0, 0, 0] and w["H"] == 4
              and w["v"] == 5]
    regression = {"class_record": regr,
                  "witnesses": [
                      {"T_rows": w["T_rows"], "status": w["status"],
                       "ell": w["ell"],
                       "aligned_prefix_count": w["aligned_prefix_count"]}
                      for w in regr_w]}
    print("regression 6.119:", json.dumps(regression, ensure_ascii=False))

    # ---- минимальные свидетели по категориям ----
    def key_min(w):
        return (len(w["b"]), w["q_v"], w["H"], w["b"], w["v"])

    by_cat: dict[str, list] = {}
    for w in all_wit:
        by_cat.setdefault(w["status"], []).append(w)
    selected = []
    for cat, ws in by_cat.items():
        ws.sort(key=key_min)
        selected.extend(ws[:25])
    # тип 2: в одном классе NO_ALIGNED_PREFIX и COMPATIBLE
    switch = [w for w in all_wit
              if w["status"] == "COMPATIBLE"
              and w["class_status"] == "CLASS_PAIR_FOUND"
              and "NO_ALIGNED_PREFIX" in
              {ww["status"] for ww in all_wit
               if ww["b"] == w["b"] and ww["H"] == w["H"]
               and ww["v"] == w["v"]}]
    switch.sort(key=key_min)
    selected.extend(switch[:25])

    with (OUT / "dr_prefix_interface_witnesses.jsonl").open("w") as fh:
        for w in selected:
            fh.write(json.dumps(w, ensure_ascii=False) + "\n")
    with (OUT / "dr_prefix_interface_pent_all.jsonl").open("w") as fh:
        for w in all_wit:
            if w["status"] == "PREFIX_EXISTS_NO_INTERFACE":
                fh.write(json.dumps(w, ensure_ascii=False) + "\n")
    with (OUT / "dr_prefix_interface_classes.jsonl").open("w") as fh:
        for c in all_cls:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    summary = {"stats": dict(tot), "witnesses_total": len(all_wit),
               "witnesses_selected": len(selected),
               "classes_total": len(all_cls),
               "regression_6_119": regression,
               "elapsed_s": round(time.time() - t0, 1)}
    (OUT / "dr_prefix_interface_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summary.items()
                      if k != "regression_6_119"}, indent=1,
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
