"""Obstruction cores несовместимости aligned prefix/suffix (PENT-корпус).

Для каждого PENT-минимизатора (tight q_v-min, cut x, suffix U):
  - demands D_x(U): пары соседних источников (y,z) suffix-строк с
    z-1 <= x, z-1 > y; demand d=(z-1,y); internal если y>0 (блок [y,z-1]),
    output observer если y==0;
  - символический max-plus replay suffix: o_y = max(c_y, max_d λ_d+s_{y,d}),
    tagged константы c_y^(v); пороги u_d = min_y (H - s_{y,d});
  - по каждому aligned P: присутствие demand-ячеек, (λ_d, τ_d), κ_P(H);
  - certificate alternatives (лемма 84): sigma_U / kappa_P / пара (d,y)
    с (λ_d,τ_d)=(H-s_{y,d},1);
  - для каждой альтернативы: полный набор ограничений
    {M_d: internal d} ∪ {C_d: u_d конечен} ∪ {EQ_alt}; если невыполним
    ни одним aligned P — перечисление ВСЕХ inclusion-минимальных
    невыполнимых подмножеств (cores) и классификация:
      A: один internal блок;  B: один output observer;
      C: internal блок + observer на правой границе (t == r);
      D: >= 2 различных internal блока;
      E: без crossing demands (чистый certificate/prefix);
      CONST: константа c_y > H (suffix отклонён независимо от P);
      OTHER: всё прочее (состав сохраняется).
  - численная регрессия DemandResponse против полного replay;
  - позитивный контроль: COMPATIBLE-партнёры тех же классов (OR по
    альтернативам <=> фактический splice OK);
  - сравнение с K-сохраняющим партнёром: что исчезло/изменилось.

Контроль шага 1: q_v пересчитан, R=K, x — последний максимум,
sigma_S(x)=0, companion-правило по соседним источникам, cap/tagged
фактических splice по raw rows.

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_obstruction_cores.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from itertools import product, combinations
from multiprocessing import Pool
from pathlib import Path

ROOT = Path("/home/work/DSE/fronts")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments/eval"))

import dr_core as dr
from fronts.cellmap.model import check_validity
from dr_locked_shared_scan import trees_of, e_prefix
from dr_prefix_interface import process_minimizer

OUT = ROOT / "experiments/eval/intermediate_pilot"
NEG = None  # -inf


# ------------------------------------------------------------ replay

def replay_levels(rows, arr):
    """levels[r][y] для активных источников; outs[r] = levels[r][0]."""
    n = len(arr)
    levels = []
    for r, row in enumerate(rows):
        srcs = [y for y in range(r + 1) if (row >> y) & 1]
        cur = {r: arr[r]}
        for i in range(len(srcs) - 2, -1, -1):
            y, z = srcs[i], srcs[i + 1]
            cur[y] = 1 + max(cur[z], levels[z - 1][y])
        levels.append(cur)
    return levels, tuple(levels[r][0] for r in range(n))


# ---------------------------------------------- suffix symbolic replay

def fmax(f1, f2):
    c = max(x for x in (f1[0], f2[0]) if x is not None) \
        if (f1[0] is not None or f2[0] is not None) else None
    s = dict(f1[1])
    for d, v in f2[1].items():
        if d not in s or v > s[d]:
            s[d] = v
    return (c, s)


def fadd1(f):
    return (None if f[0] is None else f[0] + 1,
            {d: v + 1 for d, v in f[1].items()})


def suffix_forms(rows_S, x, b, n, arr=None):
    """Demands и max-plus формы suffix-выходов.

    Возвращает (demands, out_const, out_slope) где demands — список
    (r_d, l_d), out_const[y], out_slope[y] = {d_idx: s} для y > x."""
    arr = b if arr is None else arr
    demands = []
    for r in range(x + 1, n):
        srcs = [y for y in range(r + 1) if (rows_S[r] >> y) & 1]
        for i in range(len(srcs) - 1):
            y, z = srcs[i], srcs[i + 1]
            if z - 1 <= x and z - 1 > y:
                demands.append((z - 1, y))
    demands = sorted(set(demands))
    didx = {d: i for i, d in enumerate(demands)}
    port = {}
    out_const, out_slope = {}, {}
    for r in range(x + 1, n):
        srcs = [y for y in range(r + 1) if (rows_S[r] >> y) & 1]
        cur = {r: (arr[r], {})}
        for i in range(len(srcs) - 2, -1, -1):
            y, z = srcs[i], srcs[i + 1]
            if z - 1 <= x:
                pf = (arr[y], {}) if y == z - 1 \
                    else (None, {didx[(z - 1, y)]: 0})
            else:
                pf = port[(z - 1, y)]
            cur[y] = fadd1(fmax(cur[z], pf))
        for y in srcs:
            port[(r, y)] = cur[y]
        out_const[r] = cur[0][0]
        out_slope[r] = cur[0][1]
    return demands, out_const, out_slope


# ------------------------------------------------- constraint machinery

def prefix_facts(rows_P, demands, b, H, v, x):
    """По aligned P: presence, λ, τ по demands, κ_P(H)."""
    levels, outs = replay_levels(rows_P, b[:x + 1])
    bt = tuple(b[i] + (1 if i == v else 0) for i in range(x + 1))
    levels_t, outs_t = replay_levels(rows_P, bt)
    facts = {"kappa": False, "dem": {}}
    for t in range(x + 1):
        if outs[t] == H and outs_t[t] == H + 1:
            facts["kappa"] = True
    for d in demands:
        rd, ld = d
        present = ld in levels[rd]
        if present:
            lam = levels[rd][ld]
            tau = levels_t[rd][ld] - lam
        else:
            lam = tau = None
        facts["dem"][d] = (present, lam, tau)
    return facts


def sat(con, facts, u_of):
    kind = con[0]
    if kind == "M":
        return facts["dem"][con[1]][0]
    if kind == "C":
        present, lam, _ = facts["dem"][con[1]]
        return present and lam <= u_of[con[1]]
    if kind == "KAPPA":
        return facts["kappa"]
    if kind == "EQ":
        _, d, val = con
        present, lam, tau = facts["dem"][d]
        return present and lam == val and tau == 1
    raise ValueError(con)


def all_cores(constraints, facts_list, u_of, cap_size=6):
    """Все inclusion-минимальные невыполнимые подмножества."""
    def feas(sub):
        return any(all(sat(c, f, u_of) for c in sub) for f in facts_list)
    cores = []
    m = len(constraints)
    for size in range(0, min(m, cap_size) + 1):
        for idxs in combinations(range(m), size):
            sub = [constraints[i] for i in idxs]
            if any(set(core) <= set(sub) for core in cores):
                continue
            if not feas(sub):
                cores.append(sub)
    return cores, m > cap_size and not cores


def core_type(core):
    blocks, observers, cert = set(), set(), set()
    for con in core:
        if con[0] in ("M", "C"):
            d = con[1]
            if d[1] > 0:
                blocks.add(d)          # internal demand (r,l), блок [l,r]
            else:
                observers.add(d)
        else:
            cert.add(con[0])
    if not blocks and not observers:
        return "E", blocks, observers, cert
    if len(blocks) >= 2:
        return "D", blocks, observers, cert
    if len(blocks) == 1 and not observers and not cert:
        return "A", blocks, observers, cert
    if not blocks and len(observers) == 1 and not cert:
        return "B", blocks, observers, cert
    if len(blocks) == 1 and len(observers) == 1 and not cert:
        (rd, ld), = blocks
        (t, _), = observers
        if t == rd:
            return "C", blocks, observers, cert
    return "OTHER", blocks, observers, cert


# --------------------------------------------------------- per record

def analyze_record(b, H, v, q, rec_S, x, aligned, n, e):
    """Полный разбор одного PENT-минимизатора."""
    rows_S = rec_S.rows
    demands, oc, oslope = suffix_forms(rows_S, x, b, n)
    _, oc_tag, _ = suffix_forms(rows_S, x, b, n,
                                arr=tuple(b[i] + (1 if i == v else 0)
                                          for i in range(n)))
    u_of = {}
    for i, d in enumerate(demands):
        vals = [H - oslope[y][i] for y in oc if i in oslope[y]]
        if vals:
            u_of[d] = min(vals)
    sigma_U = any(oc_tag.get(y) == H + 1 for y in oc)
    const_ok = all(c is None or c <= H for c in oc.values())
    internal = [d for d in demands if d[1] > 0]
    observers = [d for d in demands if d[1] == 0]
    facts_list = [prefix_facts(P.rows, demands, b, H, v, x)
                  for P in aligned]

    # регрессия DemandResponse против полного replay (только для P,
    # содержащих все demands: иначе Y невалиден и replay не определён)
    resp_bad = 0
    resp_checked = 0
    for P, f in zip(aligned, facts_list):
        if not all(f["dem"][d][0] for d in demands):
            continue
        resp_checked += 1
        rows_Y = tuple(P.rows) + tuple(rows_S[x + 1:])
        _, outs_Y = replay_levels(rows_Y, b)
        _, outs_Yt = replay_levels(
            rows_Y, tuple(b[i] + (1 if i == v else 0) for i in range(n)))
        for y in oc:
            pred = oc[y]
            for i, d in enumerate(demands):
                if i in oslope[y] and f["dem"][d][0]:
                    val = f["dem"][d][1] + oslope[y][i]
                    pred = val if pred is None else max(pred, val)
            if pred != outs_Y[y]:
                resp_bad += 1
            predt = oc_tag[y]
            for i, d in enumerate(demands):
                if i in oslope[y] and f["dem"][d][0]:
                    _, lam, tau = f["dem"][d]
                    val = lam + tau + oslope[y][i]
                    predt = val if predt is None else max(predt, val)
            if predt != outs_Yt[y]:
                resp_bad += 1

    # alternatives
    alts = [("sigma", None, None)]
    alts.append(("kappa", None, None))
    for d in demands:
        i = demands.index(d)
        for y in oc:
            if i in oslope[y]:
                alts.append(("pair", d, H - oslope[y][i]))
    base = [("M", d) for d in internal] + \
           [("C", d) for d in demands if d in u_of]
    result = {"demands": [list(d) for d in demands],
              "internal_blocks": [[d[1], d[0]] for d in internal],
              "observers": [list(d) for d in observers],
              "u": {str(d): u_of[d] for d in u_of},
              "slopes": {str(y): {str(demands[i]): s
                                  for i, s in oslope[y].items()}
                         for y in oc},
              "c": {str(y): oc[y] for y in oc},
              "c_tag": {str(y): oc_tag[y] for y in oc},
              "sigma_U": bool(sigma_U), "const_ok": bool(const_ok),
              "resp_bad": resp_bad, "resp_checked": resp_checked,
              "aligned_facts": [
                  {"P_rows": [hex(r) for r in P.rows],
                   "kappa": f["kappa"],
                   "dem": {str(d): list(f["dem"][d]) for d in demands}}
                  for P, f in zip(aligned, facts_list)],
              "alts": []}
    compat_any = False
    for kind, d, val in alts:
        if kind == "sigma" and not sigma_U:
            result["alts"].append({"kind": "sigma", "gate": False})
            continue
        if not const_ok:
            result["alts"].append({"kind": kind, "d": d, "val": val,
                                   "gate": False, "why": "CONST"})
            continue
        eq = []
        if kind == "kappa":
            eq = [("KAPPA",)]
        elif kind == "pair":
            eq = [("EQ", d, val)]
        full = base + eq
        feas_full = any(all(sat(c, f, u_of) for c in full)
                        for f in facts_list)
        arec = {"kind": kind, "d": d, "val": val, "gate": True,
                "feasible": bool(feas_full)}
        if feas_full:
            compat_any = True
        else:
            cores, truncated = all_cores(full, facts_list, u_of)
            ctypes = []
            for core in cores:
                t, blocks, obs, cert = core_type(core)
                ctypes.append({"type": t,
                               "constraints": [list(map(str, c))
                                               for c in core],
                               "blocks": sorted([list(bl)
                                                 for bl in blocks]),
                               "observers": sorted([list(o)
                                                    for o in obs]),
                               "cert": sorted(cert)})
            arec["cores"] = ctypes
            arec["truncated"] = bool(truncated)
        result["alts"].append(arec)
    result["compat_by_constraints"] = bool(compat_any and const_ok)
    return result


def scan_profile(b):
    b = tuple(int(x) for x in b)
    n = len(b)
    trees = trees_of(n)
    outs = [dr.eval_int(rec.rows, b)[1] for rec in trees]
    e = e_prefix(b)
    f = 2 * n - 2 + e[-1]
    h_lo, h_hi = max(b) + 1, f - (n - 1)
    records = []
    controls_bad = []
    if h_lo > h_hi:
        return records, controls_bad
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
        for v in range(n):
            tagged = [i for i, rec in enumerate(trees)
                      if outs[i][-1] == H and b[v] + rec.depths[v] == H]
            if not tagged:
                continue
            p = {i: trees[i].B + (max(outs[i]) - H) for i in tagged}
            q = min(p.values())
            if q <= C:
                continue
            mins = [i for i in tagged if p[i] == q]
            if not any(max(outs[i]) - H > 0 for i in mins):
                continue
            mrecs = [process_minimizer(trees[i], outs[i], b, H, v, q,
                                       n, e, pouts_of)
                     for i in mins]
            pents = [(i, m) for i, m in zip(mins, mrecs)
                     if m["status"] == "PREFIX_EXISTS_NO_INTERFACE"]
            if not pents:
                continue
            comps = [(i, m) for i, m in zip(mins, mrecs)
                     if m["status"] == "COMPATIBLE"
                     and m["K_T"] is not None]
            for i, m in pents:
                rec_S = trees[i]
                x = m["ell"]
                K = m["K_T"]
                # ---- контроль шага 1 по raw rows ----
                ctl = {}
                o_S = outs[i]
                ctl["q_min"] = bool(rec_S.B + (max(o_S) - H) == q)
                r = [e[xx] + rec_S.pd[xx] - H for xx in range(n)]
                R = max(r)
                ctl["tight"] = bool(R == K)
                ctl["last_max"] = bool(
                    x == max(xx for xx in range(n) if r[xx] == R))
                Bx = sum(rr.bit_count() - 1 for rr in rec_S.rows[:x + 1])
                ctl["sigma0"] = bool(Bx + o_S[x] == 2 * x + e[x])
                okv, _ = check_validity(rec_S.rows, n)
                ctl["S_valid"] = bool(okv)
                # aligned prefixes заново
                precs = trees_of(x + 1)
                po = pouts_of(x + 1)
                fp = 2 * x + e[x]
                aligned = [precs[j] for j in range(len(precs))
                           if precs[j].B == fp - H and po[j][-1] == H
                           and max(po[j]) == H]
                ctl["aligned_count"] = bool(len(aligned)
                                            == m["aligned_prefix_count"])
                arec = analyze_record(b, H, v, q, rec_S, x, aligned, n, e)
                # фактический splice-контроль: ни один aligned P не OK
                real_ok = False
                for P in aligned:
                    rows_Y = tuple(P.rows) + tuple(rec_S.rows[x + 1:])
                    okv2, _ = check_validity(rows_Y, n)
                    if okv2:
                        _, oy = dr.eval_int(rows_Y, b)
                        bpy = tuple(b[i] + (1 if i == v else 0)
                                    for i in range(n))
                        _, oyt = dr.eval_int(rows_Y, bpy)
                        if max(oy) == H and max(oyt) == H + 1:
                            real_ok = True
                ctl["pent_confirmed_replay"] = bool(not real_ok)
                ctl["constraints_match_replay"] = bool(
                    arec["compat_by_constraints"] == real_ok)
                if not all(ctl.values()):
                    controls_bad.append({"b": list(b), "H": H, "v": v,
                                         "ctl": ctl})
                # партнёры (K-сохраняющие) для сравнения
                partners = []
                for j, m2 in comps:
                    if m2["K_T"] != K:
                        continue
                    rec2 = trees[j]
                    x2 = m2["ell"]
                    dem2, oc2, os2 = suffix_forms(rec2.rows, x2, b, n)
                    u2 = {}
                    for i2, d2 in enumerate(dem2):
                        vals = [H - os2[y][i2] for y in oc2
                                if i2 in os2[y]]
                        if vals:
                            u2[d2] = min(vals)
                    partners.append({
                        "ell": x2, "tree": rec2.s,
                        "P_rows": m2["P_rows"],
                        "demands": [list(d) for d in dem2],
                        "blocks": [[d[1], d[0]] for d in dem2
                                   if d[1] > 0],
                        "u": {str(d): u2[d] for d in u2},
                        "same_cut": bool(x2 == x)})
                records.append({
                    "b": list(b), "H": H, "v": v, "C": C, "q_v": q,
                    "K": K, "ell": x, "S_rows": [hex(r_)
                                                 for r_ in rec_S.rows],
                    "S_tree": rec_S.s, "control": ctl,
                    "analysis": arec, "partners": partners})
    return records, controls_bad


def main():
    t0 = time.time()
    all_recs, all_bad = [], []
    tot = Counter()
    for n in range(2, 8):
        profs = list(product((0, 1, 2, 3), repeat=n))
        with Pool(12) as pool:
            for recs, bad in pool.imap_unordered(scan_profile, profs,
                                                 chunksize=8):
                all_recs.extend(recs)
                all_bad.extend(bad)
        print(f"N={n}: PENT={len(all_recs)} ctl_bad={len(all_bad)} "
              f"({time.time() - t0:.0f}s)", flush=True)

    type_counts = Counter()
    d_examples, type_examples = [], {}
    resp_bad_total = 0
    mismatch = 0
    for rec in all_recs:
        a = rec["analysis"]
        resp_bad_total += a["resp_bad"]
        if not rec["control"]["constraints_match_replay"]:
            mismatch += 1
        if not a["const_ok"]:
            type_counts["CONST_record"] += 1
        for alt in a["alts"]:
            if not alt.get("gate", False):
                continue
            if alt["feasible"]:
                type_counts["FEASIBLE_ALT_in_PENT!"] += 1
                continue
            for core in alt.get("cores", []):
                type_counts[core["type"]] += 1
                if core["type"] == "D":
                    d_examples.append({"rec": {k: rec[k] for k in
                                               ("b", "H", "v", "q_v",
                                                "K", "ell", "S_rows")},
                                       "alt": {k: alt[k] for k in
                                               ("kind", "d", "val")},
                                       "core": core})
                elif core["type"] not in type_examples:
                    type_examples[core["type"]] = {
                        "rec": {k: rec[k] for k in
                                ("b", "H", "v", "q_v", "K", "ell")},
                        "alt": {k: alt[k] for k in ("kind", "d", "val")},
                        "core": core}
            if alt.get("truncated"):
                type_counts["TRUNCATED"] += 1

    summary = {"PENT_records": len(all_recs),
               "control_bad": len(all_bad),
               "resp_bad_total": resp_bad_total,
               "constraints_replay_mismatch": mismatch,
               "core_type_counts": dict(type_counts),
               "type_D_examples": d_examples[:20],
               "type_examples": type_examples,
               "elapsed_s": round(time.time() - t0, 1)}
    with (OUT / "dr_obstruction_cores.jsonl").open("w") as fh:
        for rec in all_recs:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    (OUT / "dr_obstruction_cores_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("type_D_examples", "type_examples")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()