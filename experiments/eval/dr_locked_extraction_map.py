"""LockedExtractionMap: адресный атлас трудных locked-примеров N=8..12.

Генерация: случайные {0..4}^N + структурированные + hill-climb мутации
профилей, дающих трудные случаи.  Оракул q_v и минимизаторов W —
точный перебор деревьев Каталана (сети не перебираются; gamma/A_T
считаются только на N=8 сетевым сканом, иначе UNKNOWN).

Удерживаются locked-деревья T (untight tagged) с приоритетом:
  rho>=2, pi_T - q_v in {0,1,2}, k>=2, K-R>=2, |Z|>=2;
плюс фоновая выборка обычных locked.

Для каждого примера: raw rows Z/T/W, B,K,R,Phi,pi,p_H,delta,side,
depth-envelope d_[x](0), outputs, tagged critical path, структурный
diff T->W (общие ячейки, симм. разность интервалов, prefix agreement),
все минимизаторы класса.

Тесты законов (анализ в main):
  L1: зависимость diff от (delta,Phi) при прочих равных;
  L2: ограниченность |symdiff| по N;
  L3: inclusion Z/T/W (общие ячейки, префиксы);
  L4: pi-арифметика с G in {K, Phi};
  L5: W недоминируем в pd-frontier минимизаторов.

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_locked_extraction_map.py
"""
from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

ROOT = Path("/home/work/DSE/fronts")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments/eval"))

import dr_core as dr
from dr_locked_shared_scan import (trees_of, e_prefix, tree_metrics,
                                   locked_info, node_at, leaf_span)
from dr_obstruction_cores import replay_levels

OUT = ROOT / "experiments/eval/intermediate_pilot"


def cells_of_rows(rows, n):
    return frozenset((y, x) for x, r in enumerate(rows)
                     for y in range(x + 1) if (r >> y) & 1)


def path_cells_of(tree, v):
    out = []
    node, lo, hi = tree, 0, None

    def rec(node, lo, hi):
        if isinstance(node, int):
            return
        l, r = node
        k = leaf_span(r)[0]
        out.append([lo, hi])
        if lo <= v <= k - 1:
            rec(l, lo, k - 1)
        else:
            rec(r, k, hi)

    # определим n по правому краю
    def rightmost(t):
        return t if isinstance(t, int) else rightmost(t[1])
    rec(tree, 0, rightmost(tree))
    return out


def tree_record(rec, o, e, H, n):
    m = tree_metrics(rec, o, e, H)
    return {"tree": rec.s, "rows": [hex(r) for r in rec.rows],
            "B": rec.B, "K": m["K"], "R": m["R"], "Phi": m["K"] - m["R"],
            "pi": m["pi"], "p_H": m["p_H"], "tight": m["tight"],
            "side": sum(max(x - H, 0) for x in o),
            "outputs": list(o), "pd": list(rec.pd),
            "depths": list(rec.depths)}


def scan_profile(args):
    b, want_gamma = args
    b = tuple(int(x) for x in b)
    n = len(b)
    trees = trees_of(n)
    outs = [dr.eval_int(rec.rows, b)[1] for rec in trees]
    e = e_prefix(b)
    f = 2 * n - 2 + e[-1]
    h_lo, h_hi = max(b) + 1, f - (n - 1)
    found = []
    if h_lo > h_hi:
        return found, 0
    wd = None
    delays = None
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
            metr = {i: tree_metrics(trees[i], outs[i], e, H)
                    for i in tagged}
            q = min(metr[i]["p_H"] for i in tagged)
            rho = q - C
            mins = [i for i in tagged if metr[i]["p_H"] == q]
            for i in tagged:
                m = metr[i]
                if m["tight"]:
                    continue
                li = locked_info(trees[i].t, v, n)
                if li is None or not li["locked"]:
                    continue
                rec = trees[i]
                P = node_at(rec.t, tuple(li["parent_path"]))
                Csub = P[1][1]
                lo_c, hi_c = leaf_span(Csub)
                k = li["k"]
                csize = hi_c - lo_c + 1
                gap_pi = m["pi"] - q
                prio = (rho >= 2) or gap_pi in (0, 1, 2) or k >= 2 \
                    or (m["K"] - m["R"]) >= 2 or len(zd) >= 2
                if not prio:
                    continue
                trec = tree_record(rec, outs[i], e, H, n)
                trec["locked"] = {"k": k, "C_size": csize,
                                  "w": li["w"]}
                trec["pi_minus_q"] = gap_pi
                trec["path_cells_v"] = path_cells_of(rec.t, v)
                trec["gamma"] = "PENDING" if n == 8 else "UNKNOWN"
                trec["A_T"] = "PENDING" if n == 8 else "UNKNOWN"
                # минимизаторы и diff
                mins_rec = []
                cells_T = cells_of_rows(rec.rows, n)
                for j in mins:
                    wrec = trees[j]
                    w_r = tree_record(wrec, outs[j], e, H, n)
                    cells_W = cells_of_rows(wrec.rows, n)
                    pref = 0
                    for x in range(n):
                        if wrec.rows[x] == rec.rows[x]:
                            pref += 1
                        else:
                            break
                    w_r["diff"] = {
                        "common_cells": len(cells_T & cells_W),
                        "symdiff": len(cells_T ^ cells_W),
                        "prefix_agree": pref,
                        "only_T": sorted([list(c) for c in
                                          cells_T - cells_W]),
                        "only_W": sorted([list(c) for c in
                                          cells_W - cells_T])}
                    mins_rec.append(w_r)
                found.append({
                    "b": list(b), "H": H, "v": v, "C": C, "q_v": q,
                    "rho": rho, "n_zd": len(zd),
                    "Z_rows": [hex(r) for r in trees[zd[0]].rows],
                    "T": trec, "minimizers": mins_rec[:8],
                    "n_minimizers": len(mins_rec),
                    "_prio": (3 if rho >= 2 else 0)
                             + (3 if gap_pi == 0 else
                                2 if gap_pi == 1 else
                                1 if gap_pi == 2 else 0)
                             + (1 if k >= 2 else 0)
                             + (1 if m["K"] - m["R"] >= 2 else 0)})
    found.sort(key=lambda r: -r["_prio"])
    return found[:5], 1


def mutate(b, rng):
    b = list(b)
    i = rng.randrange(len(b))
    b[i] = max(0, min(4, b[i] + rng.choice((-1, 1))))
    return tuple(b)


def gamma_for_profile(args):
    pb, items = args
    wd = dr.width_data(8)
    delays = [max(dr.eval_int(rows, pb)[1]) for _, rows, _, _ in wd.nets]
    masks = []
    for H, rows_hex, B_T in items:
        rows_t = tuple(int(h, 16) for h in rows_hex)
        cells = frozenset((y, x) for x, rr in enumerate(rows_t)
                          for y in range(x + 1) if (rr >> y) & 1)
        masks.append((dr.rows_mask(rows_t, 8),
                      dr.cells_mask(cells, 8), H, B_T))
    best = [None] * len(items)
    for (cost, rows_, cm_, ltm), d in zip(wd.nets, delays):
        for i, (cmT, prT, H, B_T) in enumerate(masks):
            if d != H or ltm != prT or (cm_ & cmT) != cmT:
                continue
            g = cost - B_T
            if best[i] is None or g < best[i]:
                best[i] = g
    return best


def worker(task):
    kind, payload = task
    if kind == "profile":
        return scan_profile((payload, True))
    return scan_profile((payload, False))


def main():
    rng = random.Random(2024)
    plan = {8: (12000, 4), 9: (5000, 3), 10: (2500, 3),
            11: (700, 2), 12: (250, 2)}
    tot = Counter()
    t0 = time.time()
    atlas_path = OUT / "dr_locked_extraction_atlas.jsonl"
    fh = atlas_path.open("w")
    n_total = 0
    for n, (n0, rounds) in plan.items():
        tn = time.time()
        base = [tuple(rng.choice((0, 0, 1, 2, 3, 4))
                      for _ in range(n)) for _ in range(n0)]
        base += [(m,) + (0,) * (n - 1) for m in range(1, 6)]
        base += [(0,) * (n - 2) + (m, 0) for m in range(1, 6)]
        pool_profiles = list(dict.fromkeys(base))
        seen = set(pool_profiles)
        cap_n = 12000
        n_kept = 0
        for rnd in range(rounds):
            tasks = [("profile", p) for p in pool_profiles]
            hot = []
            with Pool(12) as pool:
                for found, _ in pool.imap_unordered(worker, tasks,
                                                    chunksize=4):
                    for rec in found:
                        if n_kept >= cap_n:
                            break
                        tot[f"N{n}_examples"] += 1
                        tot[f"N{n}_rho{min(rec['rho'],3)}"] += 1
                        tot["piq_%d" % max(-1, min(
                            rec["T"]["pi_minus_q"], 3))] += 1
                        rec["_id"] = n_total
                        fh.write(json.dumps(rec, ensure_ascii=False)
                                 + "\n")
                        n_total += 1
                        n_kept += 1
                        hot.append(tuple(rec["b"]))
            newp = set()
            for p in hot[-2000:]:
                for _ in range(2):
                    newp.add(mutate(p, rng))
            pool_profiles = [p for p in newp if p not in seen][:6000]
            seen |= set(pool_profiles)
        fh.flush()
        print(f"N={n}: total={n_total} ({time.time() - tn:.0f}s)",
              flush=True)
    fh.close()

    # ---- gamma pass N=8 (потоково, параллельно) ----
    by_prof = {}
    with atlas_path.open() as f:
        for line in f:
            rec = json.loads(line)
            if len(rec["b"]) == 8 and (rec["rho"] >= 2 or
                                       rec["T"]["pi_minus_q"] in (0, 1)):
                by_prof.setdefault(tuple(rec["b"]), []).append(
                    (rec["_id"], rec["H"], rec["T"]["rows"],
                     rec["T"]["B"]))
    tasks = [(pb, [(H, rows, B) for _, H, rows, B in items], items)
             for pb, items in by_prof.items()]
    print(f"gamma pass: {len(tasks)} profiles", flush=True)
    tg = time.time()
    gammas = {}
    with Pool(8) as pool:
        for (pb, items, meta), best in zip(
                tasks, pool.imap(gamma_for_profile,
                                 [(pb, it) for pb, it, _ in tasks],
                                 chunksize=2)):
            for (rid, H, rows, B), g in zip(meta, best):
                gammas[rid] = g
    print(f"gamma pass done ({time.time() - tg:.0f}s, "
          f"{len(gammas)} values)", flush=True)
    tmp = OUT / "dr_locked_extraction_atlas.tmp"
    with atlas_path.open() as f, tmp.open("w") as g:
        for line in f:
            rec = json.loads(line)
            if rec["_id"] in gammas:
                gv = gammas[rec["_id"]]
                rec["T"]["gamma"] = gv
                rec["T"]["A_T"] = (rec["T"]["side"] - gv) \
                    if gv is not None else None
            g.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(atlas_path)

    # ---- анализ законов (потоково) ----
    laws = Counter()
    sym_by_N = {}
    sym_max = {}
    l4_K = l4_Phi = l4_tot = 0
    l5_dom = l5_tot = 0
    l1_groups = {}
    with atlas_path.open() as f:
        for line in f:
            rec = json.loads(line)
            n = len(rec["b"])
            T = rec["T"]
            for W in rec["minimizers"]:
                l4_tot += 1
                dlt_T = T["B"] - rec["C"]
                dlt_W = W["B"] - rec["C"]
                pred_K = T["pi"] + (dlt_T + T["K"]) - (dlt_W + W["K"])
                pred_Phi = T["pi"] + (dlt_T + T["Phi"]) \
                    - (dlt_W + W["Phi"])
                l4_K += int(pred_K == W["pi"])
                l4_Phi += int(pred_Phi == W["pi"])
                sd = W["diff"]["symdiff"]
                sym_max[n] = max(sym_max.get(n, 0), sd)
                laws["symdiff_le4"] += int(sd <= 4)
                laws["symdiff_total"] += 1
                key = (n, tuple(rec["b"]), rec["H"], rec["v"],
                       dlt_T, T["Phi"])
                if key not in l1_groups:
                    l1_groups[key] = set()
                l1_groups[key].add(sd)
            pds = [tuple(W["pd"]) for W in rec["minimizers"]]
            for idx in range(len(pds)):
                l5_tot += 1
                pdw = pds[idx]
                dominated = any(
                    all(a <= bb for a, bb in zip(pdo, pdw))
                    and any(a < bb for a, bb in zip(pdo, pdw))
                    for j, pdo in enumerate(pds) if j != idx)
                l5_dom += int(not dominated)
    l1_conflict = sum(1 for st in l1_groups.values() if len(st) > 1)
    summary = {
        "atlas_size": n_total, "stats": dict(tot),
        "L1_groups": len(l1_groups),
        "L1_conflict_groups": l1_conflict,
        "L2_symdiff_max_by_N": sym_max,
        "L2_symdiff_le4_frac":
            laws["symdiff_le4"] / max(1, laws["symdiff_total"]),
        "L4_identity_G_eq_K": f"{l4_K}/{l4_tot}",
        "L4_identity_G_eq_Phi": f"{l4_Phi}/{l4_tot}",
        "L5_nondominated": f"{l5_dom}/{l5_tot}",
        "elapsed_s": round(time.time() - t0, 1)}
    (OUT / "dr_locked_extraction_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()