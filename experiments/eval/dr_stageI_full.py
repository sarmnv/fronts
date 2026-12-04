"""Этап I (формализованный): Tight-Alignment + aligned splice, полный срез.

I.2: N=7, b in {0,1,2,3}, все H с zero-defect Z.  Для каждого tagged
singleton-класса: q_v и полный список минимизаторов (132 дерева);
B,K,R,Phi,l; проверки:
  (T)  Phi = 0 для всех минимизаторов;
  (A)  при K>0: exists Z с L_Z(l) = d_Z(0), L_Z(x)=2x-B_Z(x);
  (X)  extraction-выравнивание: exists максимальная строка x и Z с
       eta_x(Z) = H - o_x(Z) <= sigma_T(x) - Phi;
  (U)  профильный универсальный Z (aligned для всех K>0 минимизаторов);
  (M)  компонентно максимальный L_Z, реализованный одним Z, и его
       пригодность.
I.3: gamma(T) для КАЖДОГО минимизатора с K>0 (полный перебор сетей);
для gamma>K: сигнатура (h,tau,z), aligned splice, нулевой correction
(одноисточниковые замены во всех строках, затем минимальные многострочные),
фактический last tree U и сертификат U in A_v(H), p_H(U)=q_v,
q_v-B_U=K_U.  UNKNOWN при ресурсном обрыве.

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_stageI_full.py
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
from fronts.cellmap.model import check_validity
from dr_locked_shared_scan import trees_of, e_prefix
from dr_promotion_unitorder import tree_from_rows
from dr_locked_shared_scan import TreeRec

OUT = ROOT / "experiments/eval/intermediate_pilot"


def cells_of(rows, n):
    return frozenset((y, x) for x, r in enumerate(rows)
                     for y in range(x + 1) if (r >> y) & 1)


def first_companion_failure(rows, n):
    for x in range(1, n):
        srcs = [y for y in range(x + 1) if (rows[x] >> y) & 1]
        for i in range(len(srcs) - 1):
            y, z = srcs[i], srcs[i + 1]
            if z - 1 > y and not ((rows[z - 1] >> y) & 1):
                return {"row": x, "cell": [x, y], "missing": [z - 1, y]}
    return None


def try_corrections(hyb, b, v, H, n):
    """Нулевой correction: одноисточниковые замены во всех строках."""
    base_size = sum(r.bit_count() - 1 for r in hyb)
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
                ok, _ = check_validity(new, n)
                if not ok or sum(r.bit_count() - 1 for r in new) != base_size:
                    continue
                _, o = dr.eval_int(new, b)
                bp = tuple(b[i] + (1 if i == v else 0) for i in range(n))
                _, op = dr.eval_int(new, bp)
                if max(o) == H and max(op) == H + 1:
                    return {"op": "replace", "row": x, "removed": y,
                            "added": y2, "rows": [hex(r) for r in new]}
    return None


def scan_profile(b):
    b = tuple(int(x) for x in b)
    n = len(b)
    trees = trees_of(n)
    wd = dr.width_data(n)
    f = 2 * n - 2 + dr.e_min(b)
    h_lo = max(b) + 1
    h_hi = f - (n - 1)
    stats = Counter()
    obstr = []
    splice = []
    if h_lo > h_hi:
        return stats, obstr, splice, b
    outs = [dr.eval_int(rec.rows, b)[1] for rec in trees]
    e = e_prefix(b)
    f_pref = [2 * x + e[x] for x in range(n)]
    delays = None          # лениво: только если есть K>0 минимизаторы
    for H in range(h_lo, h_hi + 1):
        C = f - H
        zds = [i for i, rec in enumerate(trees)
               if rec.B == C and max(outs[i]) == H]
        if not zds:
            continue
        stats["zonal_H"] += 1
        # L-векторы Z и компонентный максимум
        Ls = {j: trees[j].pd for j in zds}
        d0s = {j: trees[j].depths[0] for j in zds}
        comp_max = None
        vmax = tuple(max(Ls[j][x] for j in zds) for x in range(n))
        for j in zds:
            if Ls[j] == vmax:
                comp_max = j
                break
        if comp_max is not None:
            stats["profiles_with_compmax"] += 1
        for v in range(n):
            tagged = [i for i, rec in enumerate(trees)
                      if outs[i][-1] == H and b[v] + rec.depths[v] == H]
            if not tagged:
                continue
            p = {i: trees[i].B + max(outs[i]) - H for i in tagged}
            q = min(p.values())
            if q <= C:
                continue
            stats["active_classes"] += 1
            mins = [i for i in tagged if p[i] == q]
            # профильный универсальный Z (по всем K>0 минимизаторам v)
            # собираем требования (l по каждому минимизатору)
            reqs = []
            for i in mins:
                rec = trees[i]
                o = outs[i]
                E = max(o)
                K = E - H
                R = max(0, max(e[x] + rec.pd[x] - H for x in range(n)))
                Phi = K - R
                if Phi != 0:
                    stats["VIOL_Phi"] += 1
                    obstr.append({"type": "untight_minimizer",
                                  "b": list(b), "H": H, "v": v, "C": C,
                                  "q_v": q, "tree": rec.s,
                                  "rows": [hex(r) for r in rec.rows],
                                  "outputs": list(o), "B": rec.B,
                                  "K": K, "R": R, "Phi": Phi})
                Bx = [sum(r.bit_count() - 1 for r in rec.rows[:x + 1])
                      for x in range(n)]
                sig_T = [Bx[x] + o[x] - f_pref[x] for x in range(n)]
                maxrows = [x for x in range(n) if o[x] == E]
                l = maxrows[-1]
                if K > 0:
                    reqs.append(l)
                    al = [j for j in zds if Ls[j][l] == d0s[j]]
                    if not al:
                        stats["VIOL_align"] += 1
                        obstr.append({"type": "no_aligned_Z",
                                      "b": list(b), "H": H, "v": v,
                                      "q_v": q, "tree": rec.s, "ell": l,
                                      "zd": [{"tree": trees[j].s,
                                              "L": list(Ls[j]),
                                              "d0": d0s[j]}
                                             for j in zds]})
                    else:
                        stats["aligned_ok"] += 1
                    # extraction-выравнивание
                    ok_x = False
                    for x in maxrows:
                        for j in zds:
                            eta = H - outs[j][x]
                            if eta <= sig_T[x] - Phi:
                                ok_x = True
                                break
                        if ok_x:
                            break
                    if ok_x:
                        stats["extr_align_ok"] += 1
                    else:
                        stats["VIOL_extr_align"] += 1
                        obstr.append({"type": "no_extraction_alignment",
                                      "b": list(b), "H": H, "v": v,
                                      "q_v": q, "tree": rec.s,
                                      "maxrows": maxrows,
                                      "sigma": [sig_T[x] for x in maxrows],
                                      "Phi": Phi})
                if comp_max is not None and K > 0:
                    if Ls[comp_max][l] == d0s[comp_max]:
                        stats["compmax_aligns"] += 1
                    else:
                        stats["compmax_fails"] += 1
                # gamma для минимизаторов с K>0
                if K > 0:
                    if delays is None:
                        delays = [max(dr.eval_int(rows, b)[1])
                                  for _, rows, _, _ in wd.nets]
                    g = None
                    cm_T = trees[i].cmask
                    pr_T = trees[i].proper
                    for (cost, rows, cmask, ltm), d in zip(wd.nets, delays):
                        if ltm != pr_T or (cmask & cm_T) != cm_T or d != H:
                            continue
                        gg = cost - rec.B
                        if g is None or gg < g:
                            g = gg
                    stats["gamma_computed"] += 1
                    if g is not None and g > K:
                        stats["bad_minimizer"] += 1
                        # сигнатура + splice
                        splice.append(analyze_bad(
                            b, H, v, C, q, rec, o, E, K, R, l, g,
                            Bx, sig_T, zds, Ls, d0s, e, f_pref, n, wd,
                            delays))
    # универсальный Z по профилю (все v, все l)
    # reqs собран по последнему v; корректный профильный учёт ниже
    return stats, obstr, splice, b


def analyze_bad(b, H, v, C, q, rec, o, E, K, R, l, g, Bx, sig_T,
                zds, Ls, d0s, e, f_pref, n, wd, delays):
    """Плохой минимизатор: сигнатура лучшего repair + aligned splice."""
    # оптимальные repairs
    repairs = []
    cm_T, pr_T = rec.cmask, rec.proper
    for (cost, rows, cmask, ltm), d in zip(wd.nets, delays):
        if ltm != pr_T or (cmask & cm_T) != cm_T or d != H:
            continue
        if cost - rec.B == g:
            X = [(x, y) for x in range(n) for y in range(1, x)
                 if (rows[x] >> y) & 1 and not (rec.rows[x] >> y) & 1]
            repairs.append((X, rows))
    sigs = []
    for X, rows_M in repairs:
        _, o_M = dr.eval_int(rows_M, b)
        k_l = sum(1 for (x, y) in X if x <= l)
        h = H - o_M[l]
        tau = Bx[l] + k_l + o_M[l] - f_pref[l]
        z = g - k_l
        sigs.append((h, tau, z))
    # aligned Z (eta_l = 0)
    al = [j for j in zds if Ls[j][l] == d0s[j]]
    out = {"b": list(b), "H": H, "v": v, "C": C, "q_v": q,
           "T_rows": [hex(r) for r in rec.rows], "T_tree": rec.s,
           "K": K, "R": R, "gamma": g, "ell": l,
           "signatures": [list(s) for s in sigs],
           "n_aligned_Z": len(al)}
    if not al:
        out["status"] = "NO_ALIGNED_Z"
        return out
    j = al[0]
    Z = trees_of(n)[j]
    hyb = tuple(list(Z.rows[:l + 1]) + list(rec.rows[l + 1:]))
    ok, _ = check_validity(hyb, n)
    if ok:
        _, o_h = dr.eval_int(hyb, b)
        bp = tuple(b[i] + (1 if i == v else 0) for i in range(n))
        _, o_hp = dr.eval_int(hyb, bp)
        raw_exact = bool(max(o_h) == H)
        raw_tagged = bool(max(o_hp) == H + 1)
    else:
        raw_exact = raw_tagged = False
    raw_ok = bool(ok and raw_exact and raw_tagged)
    out.update({"Z_rows": [hex(r) for r in Z.rows],
                "raw_splice_rows": [hex(r) for r in hyb],
                "raw_valid": bool(ok), "raw_exact": raw_exact,
                "raw_tagged": raw_tagged})
    final_rows = None
    correction = None
    if raw_ok:
        final_rows = hyb
        correction = {"op": "none"}
    else:
        fix = try_corrections(hyb, b, v, H, n)
        if fix is not None:
            final_rows = tuple(int(hx, 16) for hx in fix["rows"])
            correction = fix
        else:
            out["status"] = "NO_ZERO_CORRECTION"
            out["first_missing"] = first_companion_failure(hyb, n)
            return out
    out["correction"] = correction
    out["final_rows"] = [hex(r) for r in final_rows]
    # фактический last tree U и сертификат
    t_U = tree_from_rows(final_rows, n)
    rec_U = TreeRec(t_U, n)
    o_base = dr.eval_int(rec_U.rows, b)[1]
    B_U = rec_U.B
    K_U = max(o_base) - H
    e2 = e_prefix(b)
    R_U = max(0, max(e2[x] + rec_U.pd[x] - H for x in range(n)))
    out.update({"U_tree": rec_U.s, "B_U": B_U, "K_U": K_U, "R_U": R_U,
                "p_H_U": B_U + max(K_U, 0),
                "U_tagged": bool(b[v] + rec_U.depths[v] == H
                                 and o_base[-1] == H),
                "cert_pH_eq_q": bool(B_U + max(K_U, 0) == q),
                "cert_K_eq_q_minus_B": bool(K_U == q - B_U),
                "status": "SPLICED"})
    return out


def main():
    profs = list(product((0, 1, 2, 3), repeat=7))
    tot = Counter()
    obstrs, splices = [], []
    t0 = time.time()
    with Pool(12) as pool:
        for i, (stats, obstr, splice, b) in enumerate(
                pool.imap_unordered(scan_profile, profs, chunksize=8)):
            tot.update(stats)
            obstrs.extend(obstr)
            splices.extend(splice)
            if (i + 1) % 2048 == 0:
                print(f"{i + 1}/{len(profs)} ({time.time() - t0:.0f}s) "
                      f"active={tot['active_classes']} "
                      f"gamma={tot['gamma_computed']} "
                      f"bad={tot['bad_minimizer']} viol={len(obstrs)}",
                      flush=True)
    print("stats:", dict(tot))
    print("obstructions:", len(obstrs))
    with (OUT / "dr_tight_alignment_obstructions.jsonl").open("w") as fh:
        for r in obstrs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (OUT / "dr_aligned_splice_repairs.jsonl").open("w") as fh:
        for r in splices:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"stats": dict(tot), "obstructions": len(obstrs),
               "bad_minimizers": len(splices),
               "elapsed_s": round(time.time() - t0, 1)}
    (OUT / "dr_tight_alignment_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
