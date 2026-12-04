"""Этап I.1: Tight-Alignment на N=7, b in {0,1,2,3} (полный срез).

Для каждого зонального активного singleton-класса:
  - C, q_v, полный список q_v-минимизаторов;
  - B, K, R, Phi = K - R, последний максимум l каждого минимизатора;
  - все zero-defect Z (B=C, E=H) с pd_Z[l] и d_Z(0).
Проверки:
  (T)  Phi_T = 0 для КАЖДОГО q-минимизатора;
  (A)  для каждого минимизатора с K>0 существует Z с
       d_{Z,[l]}(0) == d_Z(0)   (aligned zero-defect);
  (E)  тождество eta_l(Z) = H - o_l(Z) = d_Z(0) - d_{Z,[l]}(0)
       (там, где l правее последнего скачка arrivals).
Нарушение -> полный минимальный сертификат.

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_stageI_scan.py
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
from dr_locked_shared_scan import trees_of, e_prefix

OUT = ROOT / "experiments/eval/intermediate_pilot"


def scan_profile(b):
    b = tuple(int(x) for x in b)
    n = len(b)
    trees = trees_of(n)
    f = 2 * n - 2 + dr.e_min(b)
    h_lo = max(b) + 1
    h_hi = f - (n - 1)
    stats = Counter()
    viol = []
    if h_lo > h_hi:
        return stats, viol, b
    outs = [dr.eval_int(rec.rows, b)[1] for rec in trees]
    e = e_prefix(b)
    for H in range(h_lo, h_hi + 1):
        C = f - H
        zds = [(i, rec) for i, rec in enumerate(trees)
               if rec.B == C and max(outs[i]) == H]
        if not zds:
            continue
        stats["zonal_H"] += 1
        for v in range(n):
            tagged = [i for i, rec in enumerate(trees)
                      if outs[i][-1] == H and b[v] + rec.depths[v] == H]
            if not tagged:
                continue
            p = {i: trees[i].B + max(outs[i]) - H for i in tagged}
            q = min(p.values())
            if q <= C:
                continue
            stats["active"] += 1
            mins = [i for i in tagged if p[i] == q]
            for i in mins:
                rec = trees[i]
                o = outs[i]
                E = max(o)
                K = E - H
                R = max(0, max(e[x] + rec.pd[x] - H for x in range(n)))
                Phi = K - R
                if Phi != 0:
                    stats["VIOL_Phi"] += 1
                    viol.append({"type": "untight_minimizer",
                                 "b": list(b), "H": H, "v": v, "C": C,
                                 "q_v": q, "tree": rec.s,
                                 "rows": [hex(r) for r in rec.rows],
                                 "outputs": list(o), "B": rec.B,
                                 "K": K, "R": R, "Phi": Phi})
                if K <= 0:
                    continue
                l = max(x for x in range(n) if o[x] == E)
                aligned = None
                for j, zrec in zds:
                    if zrec.pd[l] == zrec.depths[0]:
                        aligned = j
                        break
                if aligned is None:
                    stats["VIOL_align"] += 1
                    viol.append({
                        "type": "no_aligned_Z", "b": list(b), "H": H,
                        "v": v, "C": C, "q_v": q, "tree": rec.s,
                        "rows": [hex(r) for r in rec.rows],
                        "outputs": list(o), "ell": l,
                        "zd": [{"tree": zr.s,
                                "rows": [hex(r) for r in zr.rows],
                                "pd_ell": zr.pd[l],
                                "d0": zr.depths[0]}
                               for j, zr in zds]})
                else:
                    stats["aligned_ok"] += 1
                # тождество eta (только проверка, по всем Z)
                for j, zrec in zds:
                    eta_out = H - outs[j][l]
                    eta_depth = zrec.depths[0] - zrec.pd[l]
                    if eta_out != eta_depth:
                        stats["VIOL_identity"] += 1
                        viol.append({"type": "eta_identity",
                                     "b": list(b), "H": H, "v": v,
                                     "ell": l, "Z": zrec.s,
                                     "eta_out": eta_out,
                                     "eta_depth": eta_depth})
    return stats, viol, b


def main():
    profs = list(product((0, 1, 2, 3), repeat=7))
    tot = Counter()
    viols = []
    t0 = time.time()
    with Pool(12) as pool:
        for i, (stats, viol, b) in enumerate(
                pool.imap_unordered(scan_profile, profs, chunksize=16)):
            tot.update(stats)
            viols.extend(viol)
            if (i + 1) % 4096 == 0:
                print(f"{i + 1}/{len(profs)} ({time.time() - t0:.0f}s) "
                      f"active={tot['active']} viol={len(viols)}",
                      flush=True)
    print("stats:", dict(tot))
    print("нарушений:", len(viols))
    with (OUT / "dr_stageI_violations.jsonl").open("w") as fh:
        for r in viols:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
