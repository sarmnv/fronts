"""Task 2 (corrected): atlas of positive slack at r=1.

Corrected definitions (theorist 2026-11-28):
  def(M,b) = cells(M) + H - f(b)         (NOT H - D_T)
  gap(M,b) = H - D_T(b)                  (last-tree root level on b)
  K_T      = E_T(b) - H                  (= ceil(E_T(a) - D); distinct from gap!)
Atlas subset: r = 1 points with def == 1 and gap == 0 -- no K_T=0 filter.

Per optimal net M (EXACT optimizer = full network enumeration):
  cells(M), def, gap, B_T, D_T(b), E_T(b), K_T,
  o_{N-1}(M,b) == H and o_{N-1}(M,a) == D as TWO INDEPENDENT replays,
  control E_T(a) <= D (else tree-extraction/replay bug).
Then: does an optimizer with o_{N-1}(M,a) == D exist?  For its tree:
gamma_a(T,D) (exact superset search on a) vs K_T.
Best tree witness S with price <= C+1: min B_S + E_S(b) - H over trees
with D_S(b) = H and a marked critical leaf.

Output: intermediate_pilot/atlas_r1.jsonl + atlas_r1_report.md
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")

from fronts.cellmap.model import F, evaluate_rows
from fronts.cellmap import all_networks
from fronts import thresholds as th
from check_lemma_L import last_tree_cells, canonical_from_cells, cells_of
from realized_triples import PROFS
from tree_hypothesis import gen_trees, tree_level
from lift_search import cells_of_tree, leaf_depths, canonical

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")


def ceil_f(x):
    return -((-x.numerator) // x.denominator)


def main():
    t0 = time.time()
    recs = [json.loads(l) for l in open(OUT / "zonal_certificates.jsonl")]
    r1 = [r for r in recs if r["r"] == 1]
    by_prof = defaultdict(list)
    for r in r1:
        by_prof[r["profile"]].append(r)

    nets_cache = {}
    out = open(OUT / "atlas_r1.jsonl", "w")
    for name, rs in by_prof.items():
        a = PROFS[name]
        n = len(a)
        if name not in nets_cache:
            nets = []
            for rows in all_networks(n):
                cost, outputs, _ = evaluate_rows(list(rows), a)
                nets.append((rows, cost, max(outputs)))
            nets_cache[name] = nets
        nets = nets_cache[name]

        for r in rs:
            D = Fraction(r["D"])
            H = D.numerator // D.denominator
            b = tuple(H + ceil_f(av - D) for av in a)
            f = th.equality_zone(tuple(F(x) for x in b),
                                 with_witnesses=False)["f"]
            C = f - H
            s_eq = r["s_eq"]
            opt = [(rows, outputs) for rows, cost, d in nets
                   if d == D and cost == s_eq
                   for outputs in [evaluate_rows(list(rows), a)[1]]]
            tagged = {v for v in range(n) if (D - a[v]).denominator == 1}

            optimizers = []
            atlas_members = []
            has_last_crit_a = False
            for rows, outputs in opt:
                tc = last_tree_cells(cells_of(rows), n)
                rowsT = canonical_from_cells(tc, n)
                costT, outT, _ = evaluate_rows(rowsT, b)
                costTa, outTa, _ = evaluate_rows(rowsT, a)
                eT_a = max(outTa)
                eT_b = max(outT)
                dT_b = outT[n - 1]
                K_T = int(eT_b - H)
                cells = sum(bin(x).count("1") - 1 for x in rows)
                defm = cells + H - int(f)
                gapm = int(H - dT_b)
                o_last_b = outT and None
                # независимые реплеи полной сети
                _, outM_b, _ = evaluate_rows(list(rows), b)
                o_last_a = outputs[n - 1]
                o_last_b = outM_b[n - 1]
                ctrl_ok = eT_a <= D
                info = {
                    "cells": cells, "def": defm, "gap": gapm,
                    "B_T": costT, "D_T_b": int(dT_b), "E_T_b": int(eT_b),
                    "K_T": K_T,
                    "o_last_b_H": bool(o_last_b == H),
                    "o_last_a_D": bool(o_last_a == D),
                    "control_E_T_a_le_D": bool(ctrl_ok),
                }
                optimizers.append(info)
                if o_last_a == D:
                    has_last_crit_a = True
                if defm == 1 and gapm == 0:
                    atlas_members.append((info, tc, costT))
            # gamma vs K для оптимизаторов атласа с o_last_a = D
            gammas = []
            for info, tc, costT in atlas_members:
                if not info["o_last_a_D"]:
                    continue
                base = cells_of(canonical_from_cells(tc, n))
                best = None
                for rows2, cost2, d2 in nets:
                    if d2 == D and base <= cells_of(rows2) and \
                            (best is None or cost2 < best):
                        best = cost2
                gammas.append({"B_T": costT, "K_T": info["K_T"],
                               "gamma": best - costT if best is not None
                               else None})
            # лучший древесный свидетель S с ценой <= C+1
            best_S = None
            for t in gen_trees(0, n - 1):
                if tree_level(t, b, 0, n - 1) != H:
                    continue
                sc = set()
                cells_of_tree(t, 0, n - 1, sc)
                dS0 = leaf_depths(sc, n)
                if not any(b[v] + dS0[v] == H for v in tagged):
                    continue
                costS, outS, _ = canonical(sc, n, b)
                price = costS + int(max(outS)) - H
                if price <= C + 1 and (best_S is None or price < best_S[0]):
                    best_S = (price, costS, int(max(outS)))
            rec = {
                "profile": name, "D": r["D"], "n": n, "H": H,
                "s_eq": s_eq, "q": r["q"], "C": int(C),
                "n_opt": len(opt), "optimizers": optimizers,
                "n_atlas_def1_gap0": len(atlas_members),
                "exists_opt_o_last_a_D": has_last_crit_a,
                "atlas_gammas": gammas,
                "best_S_price_le_Cp1": best_S,
            }
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(f"{name} D={r['D']}: opt={len(opt)} "
                  f"atlas={len(atlas_members)} "
                  f"last_crit_a={has_last_crit_a} "
                  f"S={best_S and best_S[0]} ({time.time()-t0:.0f}s)",
                  flush=True)
    out.close()
    print(f"DONE {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
