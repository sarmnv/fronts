"""Решающая проверка locked-гипотезы E_T = max(o_{v-1}, H) на N=8..12.

Только деревья (Каталана), никаких сетевых переборов: для каждого
профиля b, зонального H, v и каждого untight tagged locked-дерева T
проверяется:
  (F1) sigma_T(v-1) = 0            (строка v-1 — left-comb, форма);
  (F2) r_T(v-1) = o_{v-1}(T) - H;
  (F3) E_T == max(o_{v-1}(T), H)   <-- решающее предположение;
  (F4) если E_T > H, то argmax достигается на v-1;
плюс предсказания классификации:
  (P1) k>=1 или |C_sub|>=3  => q_v = C;
  (P2) k=0, |C_sub|<=2, q_v>C => q_v = C+1.

Покрытие решающего случая: отдельная стратификация по
(k, leaves_after_v = n-1-v, |C_sub|); профили: случайные {0..3},
{0,1}^N полностью (N<=10), структурированные (b_0=m; поздние блоки;
рампы; всплески после v).

При нарушении F3 — полный сертификат (останавливает tightness-маршрут).

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_locked_bign.py
"""
from __future__ import annotations

import json
import random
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
from dr_locked_shared_scan import (trees_of, e_prefix, tree_metrics,
                                   locked_info, node_at, leaf_span)

OUT = ROOT / "experiments/eval/intermediate_pilot"


def scan_profile(b):
    b = tuple(int(x) for x in b)
    n = len(b)
    trees = trees_of(n)
    outs = [dr.eval_int(rec.rows, b)[1] for rec in trees]
    e = e_prefix(b)
    f = 2 * n - 2 + e[-1]
    h_lo, h_hi = max(b) + 1, f - (n - 1)
    stats = Counter()
    viol = []
    if h_lo > h_hi:
        return stats, viol
    for H in range(h_lo, h_hi + 1):
        C = f - H
        if not any(rec.B == C and max(o) == H
                   for rec, o in zip(trees, outs)):
            continue
        stats["zonal_H"] += 1
        for v in range(1, n):
            tagged = [i for i, rec in enumerate(trees)
                      if outs[i][-1] == H and b[v] + rec.depths[v] == H]
            if not tagged:
                continue
            metr = {}
            q = None
            for i in tagged:
                m = tree_metrics(trees[i], outs[i], e, H)
                metr[i] = m
                if q is None or m["p_H"] < q:
                    q = m["p_H"]
            active = q > C
            for i in tagged:
                m = metr[i]
                if m["tight"]:
                    continue
                li = locked_info(trees[i].t, v, n)
                if li is None or not li["locked"]:
                    continue
                rec = trees[i]
                o = outs[i]
                k = li["k"]
                P = node_at(rec.t, tuple(li["parent_path"]))
                Csub = P[1][1]
                lo_c, hi_c = leaf_span(Csub)
                csize = hi_c - lo_c + 1
                lav = n - 1 - v          # листьев после v
                is_min = (m["p_H"] == q)
                stats["locked"] += 1
                stats["locked_min" if is_min else "locked_nonmin"] += 1
                stats[f"shape_k{min(k,2)}_lav{min(lav,2)}"] += 1
                pfx = "min_" if is_min else "nonmin_"
                # ---- форма ----
                Bx = sum(rr.bit_count() - 1 for rr in rec.rows[:v])
                sig = Bx + o[v - 1] - (2 * (v - 1) + e[v - 1])
                if sig != 0:
                    stats[pfx + "F1_viol"] += 1
                    viol.append({"type": "F1_sigma", "b": list(b), "H": H,
                                 "v": v, "tree": rec.s,
                                 "rows": [hex(r) for r in rec.rows],
                                 "sigma": sig})
                r_v1 = e[v - 1] + rec.pd[v - 1] - H
                if r_v1 != o[v - 1] - H:
                    stats["F2_viol"] += 1
                # ---- решающая гипотеза ----
                E = max(o)
                if E != max(o[v - 1], H):
                    stats[pfx + "F3_viol"] += 1
                    am = max(range(n), key=lambda x: o[x])
                    stats["F3_argmax_after_v"] += int(am > v)
                    stats["F3_argmax_le_v"] += int(am <= v)
                    stats["F3_gap_%d" % min(E - max(o[v - 1], H), 4)] += 1
                    viol.append({"type": pfx + "F3_hypothesis",
                                 "minimizer": bool(is_min),
                                 "b": list(b),
                                 "H": H, "v": v, "tree": rec.s,
                                 "rows": [hex(r) for r in rec.rows],
                                 "outputs": list(o), "E": E,
                                 "o_v1": o[v - 1], "k": k,
                                 "C_size": csize, "lav": lav,
                                 "q_v": q, "C": C})
                elif E > H and o[v - 1] != E:
                    stats[pfx + "F4_viol"] += 1
                # ---- классификация ----
                if k >= 1 or csize >= 3:
                    if q != C:
                        stats[pfx + "P1_viol"] += 1
                        viol.append({"type": pfx + "P1",
                                     "minimizer": bool(is_min),
                                     "b": list(b), "H": H,
                                     "v": v, "tree": rec.s, "q_v": q,
                                     "C": C, "k": k, "C_size": csize})
                elif active:
                    if q != C + 1:
                        stats[pfx + "P2_viol"] += 1
                        viol.append({"type": pfx + "P2",
                                     "minimizer": bool(is_min),
                                     "b": list(b), "H": H,
                                     "v": v, "tree": rec.s, "q_v": q,
                                     "C": C})
                stats["checked"] += 1
    return stats, viol


def profiles_for(n, n_random, rng):
    profs = []
    if n <= 10:
        profs += list(product((0, 1), repeat=n))
    for _ in range(n_random):
        profs.append(tuple(rng.choice((0, 0, 1, 2, 3)) for _ in range(n)))
    # структурированные семейства
    for m in (1, 2, 3, 4, 5):
        profs.append((m,) + (0,) * (n - 1))
        profs.append((0,) * (n - 2) + (m, 0))
        profs.append((0,) * (n - 3) + (m, 0, 0))
    for pos in range(1, n - 1):
        p = [0] * n
        p[pos] = 2
        profs.append(tuple(p))
        p2 = [0] * n
        p2[pos] = 3
        p2[0] = 1
        profs.append(tuple(p2))
    profs.append(tuple(min(3, i // 2) for i in range(n)))
    profs.append(tuple(3 for _ in range(n // 2)) + (0,) * (n - n // 2))
    return profs


def main():
    rng = random.Random(1234)
    plan = {8: 3000, 9: 2000, 10: 1200, 11: 400, 12: 200}
    tot = Counter()
    all_viol = []
    t0 = time.time()
    for n, nr in plan.items():
        profs = profiles_for(n, nr, rng)
        tn = time.time()
        with Pool(12) as pool:
            for stats, viol in pool.imap_unordered(scan_profile, profs,
                                                   chunksize=4):
                tot.update(stats)
                all_viol.extend(viol)
        print(f"N={n}: profiles={len(profs)} locked={tot['locked']} "
              f"min={tot['locked_min']} "
              f"minF3={tot['min_F3_viol']} minP1={tot['min_P1_viol']} "
              f"minP2={tot['min_P2_viol']} "
              f"nonminP1={tot['nonmin_P1_viol']} "
              f"({time.time() - tn:.0f}s)",
              flush=True)
    summary = {"stats": dict(tot), "violations": all_viol[:100],
               "n_violations": len(all_viol),
               "elapsed_s": round(time.time() - t0, 1)}
    with (OUT / "dr_locked_bign_violations.jsonl").open("w") as fh:
        for rcd in all_viol:
            fh.write(json.dumps(rcd, ensure_ascii=False) + "\n")
    (OUT / "dr_locked_bign_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summary.items()
                      if k != "violations"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()