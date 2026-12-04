"""Этап H: overshoot–slack–suffix аудит плохих tight-минимизаторов.

H.2: все 36 плохих q-минимизаторов (gamma=K+1) 20 классов
     (dr_shared_cut_norepair_classes.json), каждый optimal repair:
     полный независимый replay + сигнатура (h,tau,z), gamma-K = 1.
H.3: обмен к repairable S (min S суммарного excess), пошаговые пути,
     zero-defect prefix substitution, гибриды Z_[l] + T_suffix,
     разбор невалидных гибридов и поиск равноценного companion-фикса.
H.5: dr_extra_budget_audit.jsonl, dr_extra_budget_exchange.jsonl.

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_extra_budget_audit.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path("/home/work/DSE/fronts")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments/eval"))

import dr_core as dr
from fronts.cellmap.model import check_validity
from dr_locked_shared_scan import TreeRec, trees_of, e_prefix
from dr_rotutil import shortest_rotation_path, step_metrics
from dr_some_min_atlas import labeled_str

OUT = ROOT / "experiments/eval/intermediate_pilot"


def cells_of(rows, n):
    return frozenset((y, x) for x, r in enumerate(rows)
                     for y in range(x + 1) if (r >> y) & 1)


def cost_of(rows):
    return sum(r.bit_count() - 1 for r in rows)


def first_companion_failure(rows, n):
    """Первое (в порядке строк) нарушение companion: (row, cell, missing)."""
    for x in range(1, n):
        srcs = [y for y in range(x + 1) if (rows[x] >> y) & 1]
        for i in range(len(srcs) - 1):
            y, z = srcs[i], srcs[i + 1]
            if z - 1 > y and not ((rows[z - 1] >> y) & 1):
                return {"row": x, "cell": [x, y],
                        "missing": [z - 1, y], "next_source": z}
    return None


def tagged_replay(rows, b, v):
    n = len(b)
    _, o_b = dr.eval_int(rows, b)
    bp = tuple(b[i] + (1 if i == v else 0) for i in range(n))
    _, o_bp = dr.eval_int(rows, bp)
    return list(o_b), list(o_bp)


def tree_meta(m, b, H, n):
    """Метаданные минимизатора dr_core."""
    return {"tree": m.tree, "rows": [hex(r) for r in m.rows],
            "B": m.B, "K": m.K, "S": m.S, "gamma": m.gamma,
            "outputs": list(m.outputs), "depths": list(m.depths)}


def main():
    t0 = time.time()
    classes = json.load(open(OUT / "dr_shared_cut_norepair_classes.json"))
    audit = []
    exchanges = []
    sig_all = Counter()
    stats = Counter()
    oracle_cache = {}
    for cl in classes:
        b = tuple(cl["b"])
        H, v, C, q = cl["H"], cl["v"], cl["C"], cl["q_v"]
        n = len(b)
        if b not in oracle_cache:
            oracle_cache[b] = dr.ProfileOracle(b)
        orc = oracle_cache[b]
        mins, qq = orc.minimizers(H, v)
        assert qq == q
        e = e_prefix(b)
        f_pref = [2 * x + e[x] for x in range(n)]
        bad = [m for m in mins if m.gamma is not None and m.gamma > m.K]
        rep_ok = [m for m in mins
                  if m.gamma is not None and m.gamma <= m.K]
        # zero-defect деревья класса
        zds = []
        for trec in trees_of(n):
            if trec.B != C:
                continue
            o = dr.eval_int(trec.rows, b)[1]
            if max(o) == H:
                zds.append((trec, o))
        # min-S repairable цель
        s_best = min(rep_ok, key=lambda m: m.S) if rep_ok else None

        for T in bad:
            stats["bad_trees"] += 1
            tT = TreeRec.__new__(TreeRec)
            # метаданные T заново
            rec_T = None
            for tr in trees_of(n):
                if tr.rows == T.rows:
                    rec_T = tr
                    break
            o_T = dr.eval_int(T.rows, b)[1]
            E_T = max(o_T)
            assert o_T[-1] == H and b[v] + T.depths[v] == H
            assert T.B + T.K == q
            R_T = max(0, max(e[x] + rec_T.pd[x] - H for x in range(n)))
            assert R_T == T.K, (R_T, T.K)
            l = max(x for x in range(n) if o_T[x] == E_T)
            B_pref_T = [sum(r.bit_count() - 1 for r in T.rows[:x + 1])
                        for x in range(n)]
            for X in T.repairs:
                cells = set(cells_of(T.rows, n))
                for (x, y) in X:
                    cells.add((y, x))
                rows_M = dr.cells_to_rows(cells, n)
                ok, _ = check_validity(rows_M, n)
                lt_ok = dr.last_tree_mask(cells, n) == \
                    dr.last_tree_mask(cells_of(T.rows, n), n)
                o_b, o_bp = tagged_replay(rows_M, b, v)
                k_l = sum(1 for (x, y) in X if x <= l)
                h = H - o_b[l]
                tau = B_pref_T[l] + k_l + o_b[l] - f_pref[l]
                z = T.gamma - k_l
                sig = (h, tau, z)
                sig_all[sig] += 1
                replay_ok = bool(
                    ok and lt_ok and cost_of(rows_M) == T.B + T.gamma
                    and max(o_b) == H and max(o_bp) == H + 1
                    and h >= 0 and tau >= 0 and z >= 0
                    and h + tau + z == T.gamma - T.K)
                if not replay_ok:
                    stats["REPLAY_FAIL"] += 1
                audit.append({
                    "b": list(b), "H": H, "v": v, "q_v": q,
                    "T_rows": [hex(r) for r in T.rows],
                    "T_tree": T.tree, "X": [list(c) for c in X],
                    "M_rows": [hex(r) for r in rows_M],
                    "K": T.K, "R": R_T, "S": T.S, "gamma": T.gamma,
                    "ell": l, "k_ell": k_l, "o_ell": o_b[l],
                    "f_ell": f_pref[l], "B_prefix": B_pref_T[l],
                    "h": h, "tau": tau, "z": z,
                    "signature": list(sig), "replay_ok": replay_ok})

            # ---------- H.3: обмен ----------
            if s_best is None:
                continue
            S = s_best
            assert S.B + S.K == q and S.gamma <= S.K
            path = shortest_rotation_path(
                __import__("dr_some_min_atlas").to_labeled(T.t, 0, n - 1),
                __import__("dr_some_min_atlas").to_labeled(S.t, 0, n - 1))
            steps = []
            for tree, pos, drc, span in path:
                m = step_metrics(tree, b, H, v)
                steps.append({"tree": m["tree"],
                              "rows": m["rows"],
                              "outputs": m["outputs"],
                              "depths": m["depths"],
                              "B": m["B"], "K": m["K"],
                              "p_H": m["p_H"], "D": m["D"],
                              "tagged": m["tagged_crit"],
                              "rot_pos": list(pos) if pos else None,
                              "rot_dir": drc})
            cells_T = cells_of(T.rows, n)
            cells_S = cells_of(S.rows, n)
            sym = sorted((x, y) for (y, x) in cells_T ^ cells_S)
            # первый ряд, где ранний excess T исчезает в S
            o_S = dr.eval_int(S.rows, b)[1]
            first_excess_gone = next(
                (x for x in range(n)
                 if o_T[x] > H and o_S[x] <= H), None)
            # dependency-порты repair S
            dep = []
            for (x, y) in (S.repairs[0] if S.repairs else []):
                srcs = [yy for yy in range(x + 1)
                        if (S.rows[x] >> yy) & 1 or (x, yy) in
                        [(xx, yy2) for (yy2, xx) in []]]
                dep.append({"cell": [x, y]})
            # zero-defect substitution
            zd_info = []
            for trec, o_Z in zds:
                eta = H - o_Z[l]
                BZ_l = sum(r.bit_count() - 1
                           for r in trec.rows[:l + 1])
                ok_id = (BZ_l == B_pref_T[l] + T.K + eta)
                zd_info.append({"Z_rows": [hex(r) for r in trec.rows],
                                "eta": eta, "B_Z_l": BZ_l,
                                "identity_ok": ok_id})
            # гибрид (по первому Z; их может быть несколько)
            hybrids = []
            for trec, o_Z in zds:
                hyb = list(trec.rows[:l + 1]) + list(T.rows[l + 1:])
                hyb = tuple(hyb)
                okH, _ = check_validity(hyb, n)
                rec_h = {"Z_rows": [hex(r) for r in trec.rows],
                         "hybrid_rows": [hex(r) for r in hyb],
                         "size": cost_of(hyb), "valid": bool(okH)}
                if okH:
                    o_hb, o_hbp = tagged_replay(hyb, b, v)
                    lt = dr.last_tree_mask(cells_of(hyb, n), n)
                    rec_h.update({
                        "outputs": o_hb, "max_b": max(o_hb),
                        "tagged_ok": max(o_hbp) == H + 1,
                        "last_tree_is_S": bool(
                            lt == dr.last_tree_mask(cells_S, n)),
                        "exact": max(o_hb) == H})
                    if max(o_hb) == H and max(o_hbp) == H + 1:
                        stats["hybrid_valid_exact"] += 1
                else:
                    fail = first_companion_failure(hyb, n)
                    rec_h["first_missing_companion"] = fail
                    stats[f"missing_{tuple(fail['missing'])}"] += 1
                    # равноценный фикс: замена одного источника
                    fix = None
                    base_size = cost_of(hyb)
                    for x in range(1, n):
                        for y in range(1, x):
                            if not (hyb[x] >> y) & 1:
                                continue
                            for y2 in range(1, x):
                                if (hyb[x] >> y2) & 1 or y2 == y:
                                    continue
                                new = list(hyb)
                                new[x] = (new[x] & ~(1 << y)) | (1 << y2)
                                new = tuple(new)
                                okF, _ = check_validity(new, n)
                                if not okF or cost_of(new) != base_size:
                                    continue
                                o_f, o_fp = tagged_replay(new, b, v)
                                if max(o_f) == H and max(o_fp) == H + 1:
                                    fix = {"op": "replace",
                                           "row": x, "removed": y,
                                           "added": y2,
                                           "rows": [hex(r) for r in new]}
                                    break
                            if fix:
                                break
                        if fix:
                            break
                    rec_h["equal_cost_fix"] = fix
                    if fix:
                        stats["equal_cost_fix_found"] += 1
                    else:
                        stats["no_equal_cost_fix"] += 1
                hybrids.append(rec_h)
            exchanges.append({
                "b": list(b), "H": H, "v": v, "q_v": q,
                "T": tree_meta(T, b, H, n), "S": tree_meta(S, b, H, n),
                "S_repairs": [[list(c) for c in X] for X in S.repairs],
                "rotation_path": steps,
                "path_len": len(steps) - 1,
                "intermediate_nontagged_D_lt_H": [
                    s["D"] < H and not s["tagged"]
                    for s in steps[1:-1]],
                "cells_sym_diff": [list(c) for c in sym],
                "first_excess_gone_row": first_excess_gone,
                "zd_candidates": zd_info, "hybrids": hybrids})
            stats[f"path_len_{len(steps) - 1}"] += 1

    with (OUT / "dr_extra_budget_audit.jsonl").open("w") as fh:
        for r in audit:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (OUT / "dr_extra_budget_exchange.jsonl").open("w") as fh:
        for r in exchanges:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("stats:", dict(stats))
    print("signatures:", dict(sig_all))
    print(f"audit: {len(audit)} (T,X); exchanges: {len(exchanges)} (T,S)")
    print(f"elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
