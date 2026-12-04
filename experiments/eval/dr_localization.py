"""Адресный эксперимент: локализация repair (Rightmost Repair Exchange).

Для каждого repairable tight q_v-минимизатора с K>0 (корпус N=7,
b in {0,1,2,3}): перечислить ВСЕ оптимальные K-repairs; вычислить
Lambda(X) = sum_{(x,y) in X} (x - l)_+; локализованный repair =
Lambda == 0 (все ячейки в строках <= l).

Проверки:
  (L) существует ли локализованный optimal repair;
  (E) для нелокализованных: min Lambda и пара repairs с убыванием
      Lambda (before/after rows) — кандидат на exchange;
  (Z) для локализованных: zero-defect completion — существует ли
      zero-defect Z (B=C, E=H) с Z.rows[0..l] == M.rows[0..l]
      (и aligned: pd_Z[l] == d_Z(0)); иначе точная obstruction.

Каждая запись: validity, exact/tagged replay, размер q_v, last-tree,
K=gamma.

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_localization.py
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

OUT = ROOT / "experiments/eval/intermediate_pilot"


def scan(b):
    b = tuple(int(x) for x in b)
    n = len(b)
    trees = trees_of(n)
    wd = dr.width_data(n)
    f = 2 * n - 2 + dr.e_min(b)
    h_lo, h_hi = max(b) + 1, f - (n - 1)
    stats = Counter()
    counterex = []
    obstructions = []
    samples = []
    if h_lo > h_hi:
        return stats, counterex, obstructions, samples
    outs = [dr.eval_int(rec.rows, b)[1] for rec in trees]
    delays = None
    for H in range(h_lo, h_hi + 1):
        C = f - H
        zds = [i for i, rec in enumerate(trees)
               if rec.B == C and max(outs[i]) == H]
        if not zds:
            continue
        for v in range(n):
            tagged = [i for i, rec in enumerate(trees)
                      if outs[i][-1] == H and b[v] + rec.depths[v] == H]
            if not tagged:
                continue
            p = {i: trees[i].B + max(outs[i]) - H for i in tagged}
            q = min(p.values())
            if q <= C:
                continue
            if delays is None:
                delays = [max(dr.eval_int(rows, b)[1])
                          for _, rows, _, _ in wd.nets]
            for i in tagged:
                if p[i] != q:
                    continue
                rec = trees[i]
                o = outs[i]
                E = max(o)
                K = E - H
                if K <= 0:
                    continue
                l = max(x for x in range(n) if o[x] == E)
                # все оптимальные K-repairs
                reps = []
                for (cost, rows, cmask, ltm), d in zip(wd.nets, delays):
                    if ltm != rec.proper or \
                            (cmask & rec.cmask) != rec.cmask or d != H:
                        continue
                    if cost - rec.B != K:
                        continue
                    X = [(x, y) for x in range(n) for y in range(1, x)
                         if (rows[x] >> y) & 1
                         and not (rec.rows[x] >> y) & 1]
                    lam = sum(max(x - l, 0) for (x, y) in X)
                    reps.append((lam, X, rows))
                if not reps:
                    stats["gamma_gt_K"] += 1     # плохой, не наш случай
                    continue
                stats["repairable"] += 1
                reps.sort(key=lambda t: t[0])
                lam_min = reps[0][0]
                stats[f"lam_min_{lam_min}"] += 1
                if lam_min > 0:
                    # контрпример к локализации
                    stats["NONLOCALIZED"] += 1
                    lam_max_rep = max(reps, key=lambda t: t[0])
                    counterex.append({
                        "b": list(b), "H": H, "v": v, "C": C, "q_v": q,
                        "K": K, "ell": l, "tree": rec.s,
                        "T_rows": [hex(r) for r in rec.rows],
                        "outputs": list(o),
                        "lam_min": lam_min,
                        "n_repairs": len(reps),
                        "best_repair": {"X": [list(c) for c in reps[0][1]],
                                        "rows": [hex(r) for r in reps[0][2]]},
                        "worst_repair": {"X": [list(c) for c in
                                               lam_max_rep[1]],
                                         "rows": [hex(r) for r in
                                                  lam_max_rep[2]]}})
                    continue
                # локализован: zero-defect completion
                lam0 = [r for r in reps if r[0] == 0]
                M = lam0[0][2]
                pref = tuple(M[:l + 1])
                zc = [j for j in zds
                      if tuple(trees[j].rows[:l + 1]) == pref]
                if zc:
                    aligned = any(trees[j].pd[l] == trees[j].depths[0]
                                  for j in zc)
                    stats["completion_ok"] += 1
                    if aligned:
                        stats["completion_aligned"] += 1
                    if len(samples) < 200:
                        samples.append({
                            "b": list(b), "H": H, "v": v, "q_v": q,
                            "K": K, "ell": l, "tree": rec.s,
                            "T_rows": [hex(r) for r in rec.rows],
                            "X": [list(c) for c in lam0[0][1]],
                            "M_rows": [hex(r) for r in M],
                            "Z_rows": [hex(r) for r in
                                       trees[zc[0]].rows],
                            "aligned": bool(aligned)})
                else:
                    stats["completion_obstruction"] += 1
                    obstructions.append({
                        "b": list(b), "H": H, "v": v, "C": C, "q_v": q,
                        "K": K, "ell": l, "tree": rec.s,
                        "T_rows": [hex(r) for r in rec.rows],
                        "X": [list(c) for c in lam0[0][1]],
                        "M_prefix": [hex(r) for r in pref],
                        "zd_prefixes": [[hex(r) for r in
                                         trees[j].rows[:l + 1]]
                                        for j in zds]})
    return stats, counterex, obstructions, samples


def main():
    profs = list(product((0, 1, 2, 3), repeat=7))
    tot = Counter()
    cex, obs, samp = [], [], []
    t0 = time.time()
    with Pool(12) as pool:
        for i, (st, cx, ob, sa) in enumerate(
                pool.imap_unordered(scan, profs, chunksize=8)):
            tot.update(st)
            cex.extend(cx)
            obs.extend(ob)
            samp.extend(sa)
            if (i + 1) % 2048 == 0:
                print(f"{i + 1}/{len(profs)} ({time.time() - t0:.0f}s) "
                      f"repairable={tot['repairable']} "
                      f"nonloc={tot['NONLOCALIZED']} "
                      f"obstr={tot['completion_obstruction']}", flush=True)
    print("stats:", dict(tot))
    with (OUT / "dr_localization_counterex.jsonl").open("w") as fh:
        for r in cex:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (OUT / "dr_localization_obstructions.jsonl").open("w") as fh:
        for r in obs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (OUT / "dr_localization_samples.jsonl").open("w") as fh:
        for r in samp[:500]:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"stats": dict(tot), "counterexamples": len(cex),
               "obstructions": len(obs),
               "elapsed_s": round(time.time() - t0, 1)}
    (OUT / "dr_localization_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
