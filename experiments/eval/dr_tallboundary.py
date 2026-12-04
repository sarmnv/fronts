"""TallBoundary-атлас (задание теоретика 2026-12-02, часть 1).

Часть A: полный разбор трёх over-budget деревьев из dr_zside_structural
(одна конфигурация: b=(1,0,0,2,*,0,0), H=4, T=(((0,0),0),(0,(0,(0,0)))),
вставка (4,3)).  Для каждого: все q-минимизаторы, lower-side
альтернативы, кратчайшие вращательные пути с метриками B,K,S,E,D,
глубинами, tagged-критичными листьями на каждом шаге; какое вращение
меняет избыточную цепь и связано ли оно с листом b_l=H-2, d_l=2;
точный gamma остатка после вставки (не только первый descending-шаг).

Часть B: адресная генерация новых примеров обеих форм (TallBoundary)
подстановкой в символьные ограничения внутри малых ширин:
  companion: Q=P=H-1   (z-1=a, B=P)
  self:      Q=H, P=H-1 (x=a, A=P)
Перебор профилей N=4..7, значения 0..3, H из h_window; задачи с
q-минимизатором side>0 и tree-preserving DomIns-вставкой с dS>=2;
классификация первого residual-шага.  Для каждого найденного примера:
независимое подтверждение q-минимальности, точный gamma остатка,
DomComp-проверка всех вставок, наличие lower-side минимизатора
(отсутствие = контрпример к (SDic)), вращательные пути.

Никакого перебора N>=8.  Zone-статус (Delta) вычисляется только для
найденных кандидатов.

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_tallboundary.py
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import dr_core as dr
from dr_some_min_atlas import to_labeled, labeled_str
from dr_rotutil import (rotations_pos, shortest_rotation_path, step_metrics,
                        path_with_metrics, levels_of, bare, first_descent,
                        domins_candidates, insert_measure, tallboundary_form,
                        excess_chains)

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")
JSONL = OUT / "dr_tallboundary.jsonl"
REPORT = OUT / "dr_tallboundary_report.md"

# известные over-budget случаи (дерево по depths)
KNOWN = [((1, 0, 0, 2, 0, 0, 0), 4, (6,)),
         ((1, 0, 0, 2, 1, 0, 0), 4, (5, 6))]
KNOWN_DEPTHS = (3, 3, 2, 2, 3, 4, 4)
KNOWN_A = 4

_O: dict = {}


def oracle_for(b):
    if b not in _O:
        _O[b] = dr.ProfileOracle(b)
    return _O[b]


def h_window(b):
    n = len(b)
    hi = max(b) + n
    return [H for H in range(1, hi + 1)
            if dr.arrival_snir_C(b, H) >= n - 1]


# ------------------------------------------------------------ scan

def scan_profile(b):
    """Все (H, tree, insertion) с q-минимизатором side>0, tree-preserving
    DomIns dS>=2 и первым шагом self/companion."""
    b = tuple(b)
    n = len(b)
    o = oracle_for(b)
    outs = o.tree_outputs()
    found = []
    for H in h_window(b):
        by_v = {}
        for v in range(n):
            cand = []
            for (t, depths, rows, cmask, B, proper), ot in zip(o.wd.trees,
                                                              outs):
                if ot[-1] != H or b[v] + depths[v] != H:
                    continue
                E = max(ot)
                K = E - H
                S = sum(max(x - H, 0) for x in ot)
                cand.append((B + K, depths, rows, proper, B, K, S))
            if not cand:
                continue
            q = min(c[0] for c in cand)
            for p, depths, rows, proper, B, K, S in cand:
                if p != q or S - K <= 0:
                    continue
                by_v.setdefault(depths, {"rows": rows, "proper": proper,
                                         "B": B, "K": K, "S": S,
                                         "q": q, "vs": []})
                by_v[depths]["vs"].append(v)
        for depths, m in by_v.items():
            for cd in domins_candidates(m["rows"], b):
                if not cd["domination"]:
                    continue
                x = cd["x"]
                meas = insert_measure(m["rows"], b, H, x, m["proper"])
                if meas["delta_S"] < 2 or not meas["tree_preserved"]:
                    continue
                tb = tallboundary_form(m["rows"], b, H, x)
                if tb["form"] not in ("self", "companion"):
                    continue
                found.append({"b": list(b), "H": H, "vs": m["vs"],
                              "depths": list(depths),
                              "tree": None, "a": x,
                              "form": tb["form"],
                              "form_ok": tb.get("form_ok"),
                              "Q": tb["Q"], "P": tb["P"],
                              "B": m["B"], "K": m["K"], "S": m["S"],
                              "q": m["q"], "delta_S": meas["delta_S"],
                              "step": tb["step"]})
    return found


# ------------------------------------------------------- enrichment

def exact_residual(o, rows_after, H, proper_T, B_T):
    """Точный минимальный остаток поверх rows_after с последним деревом
    T и задержкой H (число ячеек сверх rows_after)."""
    n = o.n
    mask_after = dr.rows_mask(tuple(rows_after), n)
    delays = o.net_delays()
    best = None
    best_rows = None
    for (cost, rows, cmask, ltm), d in zip(o.wd.nets, delays):
        if ltm != proper_T or (cmask & mask_after) != mask_after:
            continue
        if d != H:
            continue
        extra = cost - (B_T + 1)
        if best is None or extra < best:
            best = extra
            best_rows = rows
    return best, best_rows


def enrich(case):
    """Полный сертификат одного TallBoundary-кандидата."""
    b = tuple(case["b"])
    H = case["H"]
    a = case["a"]
    n = len(b)
    o = oracle_for(b)
    outs = o.tree_outputs()
    by_depths = {tuple(tr[1]): tr for tr in o.wd.trees}
    t, depths, rows, cmask, B_T, proper = by_depths[tuple(case["depths"])]
    v0 = case["vs"][0]

    # --- независимое подтверждение q-минимальности: per-v списки ---
    # (исправление: минимизаторы зависят от v через tagged-критичность;
    # ранее список строился только по v0 — 7 неполных записей)
    by_depths_t = {tuple(tr[1]): tr for tr in o.wd.trees}
    mins_by_v = {}
    for vv in case["vs"]:
        cand = []
        for (t2, d2, r2, c2, B2, p2), ot in zip(o.wd.trees, outs):
            if ot[-1] != H or b[vv] + d2[vv] != H:
                continue
            E = max(ot)
            K = E - H
            S = sum(max(x - H, 0) for x in ot)
            cand.append((B2 + K, d2, B2, K, S, ot))
        q_v = min(c[0] for c in cand)
        mins_by_v[vv] = {
            "q": q_v,
            "minimizers": [{"depths": list(d2), "B": B2, "K": K2, "S": S2,
                            "side": S2 - K2, "outputs": list(ot)}
                           for p, d2, B2, K2, S2, ot in cand if p == q_v]}
    q = mins_by_v[v0]["q"]
    K_T, S_T = case["K"], case["S"]
    assert B_T + K_T == q == case["q"], "q-минимальность не подтверждена"
    mins = mins_by_v[v0]["minimizers"]
    lower_by_v = {}
    for vv, mv in mins_by_v.items():
        # side исходного дерева в задаче (b,H,vv): оно минимизатор и там
        side_v = next((m["side"] for m in mv["minimizers"]
                       if m["depths"] == list(depths)), None)
        lower_by_v[vv] = [m for m in mv["minimizers"]
                          if side_v is not None and m["side"] < side_v]
    lower = lower_by_v[v0]

    # --- избыточная цепь до вставки ---
    chains = excess_chains(rows, b, H)

    # --- вставка и точный остаток ---
    meas = insert_measure(rows, b, H, a, proper)
    rows_after = tuple(int(h, 16) for h in meas["rows_after"])
    res_gamma, res_rows = exact_residual(o, rows_after, H, proper, B_T)
    gamma_T, _ = o.gamma_and_repairs(cmask, H, proper)

    # --- DomComp: есть ли другая вставка с остатком <= K-1 ---
    domcomp = None
    for cd in domins_candidates(rows, b):
        if not cd["domination"]:
            continue
        m2 = insert_measure(rows, b, H, cd["x"], proper)
        if m2["delta_S"] < 2 or not m2["tree_preserved"]:
            continue
        g2, _ = exact_residual(o, tuple(int(h, 16) for h in m2["rows_after"]),
                               H, proper, B_T)
        if g2 is not None and g2 <= K_T - 1:
            domcomp = {"x": cd["x"], "residual": g2}
            break

    # --- высокие листья b_l = H-2, глубина в T ---
    tall = [{"leaf": i, "b": b[i], "depth": depths[i]}
            for i in range(n) if b[i] == H - 2]
    tall_ab = [tl for tl in tall if tl["leaf"] in (a - 1, a)]

    # --- вращательные пути к lower-side минимизаторам (per v) ---
    src = to_labeled(t, 0, n - 1)
    paths_by_v = {}
    for vv, low in lower_by_v.items():
        paths = []
        for m in low:
            dst = to_labeled(by_depths[tuple(m["depths"])][0], 0, n - 1)
            pm = path_with_metrics(src, dst, b, H, vv)
            if pm is None:
                continue
            for i, st in enumerate(pm):
                st["excess_changed"] = (i > 0 and
                                        st["excess_rows"] != pm[i - 1]["excess_rows"])
                if tall_ab:
                    tl = tall_ab[0]["leaf"]
                    st["tall_leaf_depth"] = st["depths"][tl]
                    st["rot_touches_tall"] = (
                        st["rot_span"] is not None and
                        st["rot_span"][0] <= tl <= st["rot_span"][1])
            paths.append({"to_depths": m["depths"], "to_side": m["side"],
                          "length": len(pm) - 1, "steps": pm})
        paths_by_v[vv] = paths
    paths = paths_by_v[v0]

    # --- zone-статус ---
    Delta = o.Delta(H)

    # --- tagged-exactness лучшей сети остатка ---
    tagged = None
    if res_rows is not None:
        bplus = tuple(bb + (1 if i == v0 else 0) for i, bb in enumerate(b))
        d_b = max(dr.eval_int(res_rows, b)[1])
        d_bp = max(dr.eval_int(res_rows, bplus)[1])
        tagged = {"D_b": d_b, "D_bplus": d_bp,
                  "tagged_exact": bool(d_b == H and d_bp == H + 1)}

    return {"b": list(b), "H": H, "vs": case["vs"], "v_used": v0,
            "tree": labeled_str(src), "depths": list(depths),
            "a": a, "form": case["form"], "form_ok": case["form_ok"],
            "Q": case["Q"], "P": case["P"], "step": case["step"],
            "q": q, "B": B_T, "K": K_T, "S": S_T, "side": S_T - K_T,
            "outputs": list(outs[o.wd.trees.index(by_depths[tuple(depths)])]),
            "minimizers": mins, "lower_side": lower,
            "n_lower_side": len(lower),
            "minimizers_by_v": {str(vv): mv for vv, mv in mins_by_v.items()},
            "lower_side_count_by_v": {str(vv): len(lv)
                                      for vv, lv in lower_by_v.items()},
            "n_minimizers_by_v": {str(vv): len(mv["minimizers"])
                                  for vv, mv in mins_by_v.items()},
            "sdic_alternative_exists": len(lower) > 0,
            "sdic_alternative_all_v": all(len(lv) > 0
                                          for lv in lower_by_v.values()),
            "excess_chains": chains,
            "insertion": {"a": a, "delta_S": meas["delta_S"],
                          "dropped_rows": meas["dropped_rows"],
                          "outputs_after": meas["outputs_after"]},
            "residual_gamma": res_gamma,
            "residual_within_budget": (res_gamma is not None and
                                       res_gamma <= K_T - 1),
            "residual_best_rows": ([hex(r) for r in res_rows]
                                   if res_rows else None),
            "gamma_T": gamma_T,
            "domcomp": domcomp,
            "tall_leaves": tall, "tall_leaves_ab": tall_ab,
            "delta_zone": Delta,
            "tagged_best_residual": tagged,
            "rotation_paths": paths,
            "rotation_paths_by_v": {str(vv): pp
                                    for vv, pp in paths_by_v.items()}}


# ------------------------------------------------------------ part A

def part_a():
    print("=== Часть A: разбор 3 известных over-budget случаев ===",
          flush=True)
    cases = []
    for b, H, vs in KNOWN:
        found = scan_profile(b)
        hit = [f for f in found
               if f["H"] == H and tuple(f["depths"]) == KNOWN_DEPTHS
               and f["a"] == KNOWN_A]
        assert hit, f"известный случай {b} не воспроизведён сканом"
        for f in hit:
            f["vs"] = [v for v in f["vs"] if v in vs] or f["vs"]
            cases.append(f)
    enriched = []
    for f in cases:
        e = enrich(f)
        enriched.append(e)
        print(f"  b={e['b']} H={e['H']} vs={e['vs']} form={e['form']} "
              f"Q={e['Q']} P={e['P']} residual={e['residual_gamma']} "
              f"(K={e['K']}) gamma_T={e['gamma_T']} "
              f"lower_side={e['n_lower_side']} Delta={e['delta_zone']}",
              flush=True)
    return enriched


# ------------------------------------------------------------ part B

def part_b(done_a):
    print("=== Часть B: адресная генерация N=4..7, значения 0..3 ===",
          flush=True)
    t0 = time.time()
    jobs = []
    for n in (4, 5, 6, 7):
        jobs.extend(product(range(4), repeat=n))
    print(f"  профилей: {len(jobs)}", flush=True)
    found = []
    done = 0
    with mp.Pool(5) as pool:
        for res in pool.imap_unordered(scan_profile, jobs, chunksize=16):
            found.extend(res)
            done += 1
            if done % 2000 == 0:
                print(f"  {done}/{len(jobs)} профилей, кандидатов "
                      f"{len(found)}, {time.time()-t0:.0f}s", flush=True)
    print(f"  скан завершён: {len(found)} кандидатов, "
          f"{time.time()-t0:.0f}s", flush=True)
    # дедупликация против части A
    seen_a = {(tuple(e["b"]), e["H"], tuple(e["depths"]), e["a"])
              for e in done_a}
    fresh = [f for f in found
             if (tuple(f["b"]), f["H"], tuple(f["depths"]), f["a"])
             not in seen_a]
    print(f"  новых (не из части A): {len(fresh)}; обогащение...",
          flush=True)
    enriched = []
    for i, f in enumerate(fresh):
        enriched.append(enrich(f))
        if (i + 1) % 20 == 0:
            print(f"  обогащено {i+1}/{len(fresh)}, "
                  f"{time.time()-t0:.0f}s", flush=True)
    return enriched


# ------------------------------------------------------------ report

def summarize(enriched_a, enriched_b):
    allc = enriched_a + enriched_b
    lines = ["# TallBoundary-атлас", ""]
    lines.append(f"- известных over-budget случаев: {len(enriched_a)}")
    lines.append(f"- новых примеров: {len(enriched_b)}")
    from collections import Counter
    forms = Counter(c["form"] for c in allc)
    lines.append(f"- формы: {dict(forms)}")
    noalt = [c for c in allc if not c["sdic_alternative_exists"]]
    lines.append(f"- без lower-side альтернативы (контрпример (SDic)): "
                 f"{len(noalt)}")
    overb = [c for c in allc if not c["residual_within_budget"]]
    lines.append(f"- over-budget остатков (точный gamma > K-1): {len(overb)}")
    domcomp_no = [c for c in allc if c["domcomp"] is None]
    lines.append(f"- без DomComp: {len(domcomp_no)}")
    zone = Counter(c["delta_zone"] for c in allc)
    lines.append(f"- Delta: {dict(zone)}")
    lines.append(f"- form_ok=False: {sum(1 for c in allc if not c['form_ok'])}")
    return lines


def main():
    t0 = time.time()
    a = part_a()
    b = part_b(a)
    allc = a + b
    with open(JSONL, "w") as fh:
        for c in allc:
            fh.write(json.dumps(c) + "\n")
    lines = summarize(a, b)
    lines.append(f"- время: {time.time()-t0:.0f}s")
    REPORT.write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
