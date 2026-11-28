"""Zero-slack OPTIMIZER search + extended (Z) check.

Main test (theorist 2026-11-28): for original intermediate points with
r >= 1, enumerate optimal tagged exact networks (full network
enumeration = exact optimizer).  Since cells = C + r, def = cells + H -
f = r automatically, so:
  zero-slack diagonal  <=>  gap = H - D_T(b) = r  <=>  D_T(b) = H - r
  positive slack       <=>  D_T(b) > H - r.
For each zero-slack optimizer save chi (real marks), critical tagged
leaves v (b_v + depth_{T_x}(v) = H for some output x at level H), T,
and check the strengthened hypothesis (Z): a tree S with
E_S = D_S = H, b_v + d_S(v) = H, d_S(0) = H - e_min(b), B_S = C.

Expected outcome: NO zero-slack optimizers at r >= 1 (a (Z)-witness
would be a cheaper exact network).  Any find is a (Z) counterexample
or a protocol bug -- save everything.

Also: extended synthetic (Z) pool -- heterogeneous integer profiles
(entries 0..5), N = 5..7, all H with zero-slack trees; verify (Z).

    ulimit -v 8388608 && .venv/bin/python -u \
        experiments/eval/zero_slack_opt.py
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
from lift_search import cells_of_tree, leaf_depths, tx_cells, rot_distance
from realized_triples import PROFS
from tree_hypothesis import gen_trees

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")


def ceil_f(x):
    return -((-x.numerator) // x.denominator)


def check_Z(b, H, n, v, T_cells, dT0):
    """Find best S per (Z); returns witness or None."""
    emin = int(th.e_min(tuple(F(x) for x in b)))
    target_d0 = H - emin
    best = None
    for s in gen_trees(0, n - 1):
        sc = set()
        cells_of_tree(s, 0, n - 1, sc)
        costS = 2 * n - 2 - leaf_depths(sc, n)[0]
        # D_S(b) = H and E_S(b) = H and b_v + d_S(v) = H and d_S(0)=target
        per_row = [set() for _ in range(n)]
        for u, w in sc:
            per_row[w].add((u, w))
        from fronts.cellmap.model import tree_to_rows
        rowsS = tree_to_rows(n, per_row)
        _, outS, _ = evaluate_rows(rowsS, b)
        if outS[n - 1] != H or max(outS) != H:
            continue
        dS0 = leaf_depths(sc, n)
        if dS0[v] != H - b[v] or dS0[0] != target_d0:
            continue
        key = (costS, -dS0[0])
        if best is None or key < best[0]:
            best = (key, s, sc, costS, dS0)
    return best, target_d0


def main():
    t0 = time.time()
    zrecs = [json.loads(l) for l in open(OUT / "zonal_certificates.jsonl")]
    by_prof = defaultdict(list)
    for r in zrecs:
        if r["r"] >= 1:
            by_prof[r["profile"]].append(r)

    out = open(OUT / "zero_slack_opt.jsonl", "w")
    stats = {"points": 0, "opt": 0, "zs": 0, "ps": 0}
    for name, rs in by_prof.items():
        a = PROFS[name]
        n = len(a)
        nets = []
        for rows in all_networks(n):
            cost, outputs, _ = evaluate_rows(list(rows), a)
            nets.append((rows, cost, max(outputs), outputs))
        for r in rs:
            D = Fraction(r["D"])
            H = D.numerator // D.denominator
            b = tuple(H + ceil_f(av - D) for av in a)
            f = int(th.equality_zone(tuple(F(x) for x in b),
                                     with_witnesses=False)["f"])
            C = f - H
            rr = r["r"]
            assert C + rr == r["s_eq"], (name, r["D"])
            tagged = {v for v in range(n) if (D - a[v]).denominator == 1}
            opt = [(rows, outputs) for rows, cost, d, outputs in nets
                   if d == D and cost == r["s_eq"]]
            stats["points"] += 1
            for rows, outputs in opt:
                stats["opt"] += 1
                cells = sum(bin(x).count("1") - 1 for x in rows)
                deff = cells + H - f
                tc = last_tree_cells(cells_of(rows), n)
                rowsT = canonical_from_cells(tc, n)
                _, outT, _ = evaluate_rows(rowsT, b)
                dT_b = outT[n - 1]
                gap = H - int(dT_b)
                if gap != deff:      # zero-slack diagonal
                    stats["ps"] += 1
                    continue
                stats["zs"] += 1
                # критические tagged-листы в выходах уровня H
                vs = set()
                for x in range(n):
                    if outT[x] != H:
                        continue
                    xc = tx_cells(rowsT, x)
                    dd = leaf_depths(xc, n)
                    for v in tagged:
                        if b[v] + dd[v] == H:
                            vs.add(v)
                for v in sorted(vs):
                    zres, target = check_Z(b, H, n, v, tc,
                                           leaf_depths(tc, n))
                    rec = {
                        "profile": name, "D": r["D"], "n": n, "r": rr,
                        "H": H, "C": C, "cells": cells,
                        "d_T_b": int(dT_b), "chi": sorted(tagged), "v": v,
                        "T_cells": sorted(tc),
                        "Z_witness": None if zres is None else {
                            "B_S": zres[3], "d_S0": zres[4],
                            "target_d0": target,
                        },
                    }
                    out.write(json.dumps(rec) + "\n")
                    out.flush()
        print(f"{name}: opt={stats['opt']} zero_slack={stats['zs']} "
              f"pos_slack={stats['ps']} ({time.time()-t0:.0f}s)", flush=True)
    out.close()

    # ---- extended synthetic (Z) ----
    s_out = open(OUT / "synth_Z.jsonl", "w")
    n_syn = n_syn_zs = n_syn_Zok = 0
    for n, vmax in ((5, 5), (6, 4), (7, 3)):
        def gen_profiles(k, lo, hi_max):
            if k == 0:
                yield ()
            else:
                for v in range(lo, hi_max + 1):
                    for rest in gen_profiles(k - 1, v, hi_max):
                        yield (v,) + rest
        for b in gen_profiles(n, 0, vmax):
            f = int(th.equality_zone(tuple(F(x) for x in b),
                                     with_witnesses=False)["f"])
            for H in range(max(b) + 1, f - (n - 1) + 1):
                C = f - H
                for t in gen_trees(0, n - 1):
                    tc = set()
                    cells_of_tree(t, 0, n - 1, tc)
                    dT0 = leaf_depths(tc, n)
                    costT = 2 * n - 2 - dT0[0]
                    rowsT = canonical_from_cells(tc, n)
                    _, outT, _ = evaluate_rows(rowsT, b)
                    eT, dT = int(max(outT)), int(outT[n - 1])
                    if eT != H or dT >= H:
                        continue
                    rr = H - dT
                    if rr < 1 or costT != C + rr:
                        continue
                    n_syn += 1
                    n_syn_zs += 1
                    # (Z) для каждого критического листа
                    for x in range(n):
                        if outT[x] != H:
                            continue
                        xc = tx_cells(rowsT, x)
                        dd = leaf_depths(xc, n)
                        for v in range(n):
                            if b[v] + dd[v] != H:
                                continue
                            zres, target = check_Z(b, H, n, v, tc, dT0)
                            ok = zres is not None
                            n_syn_Zok += ok
                            s_out.write(json.dumps({
                                "n": n, "b": list(b), "H": H, "r": rr,
                                "v": v, "Z_ok": ok,
                                "target_d0": target}) + "\n")
                    break  # один T на (b,H,r) достаточно для (Z)-проверки
        s_out.flush()
        print(f"synth n={n} (0..{vmax}): instances={n_syn} Z_ok={n_syn_Zok} "
              f"({time.time()-t0:.0f}s)", flush=True)
    s_out.close()
    print(f"DONE {time.time()-t0:.0f}s; zero-slack optimizers: "
          f"{stats['zs']}; synth: {n_syn_zs} instances, {n_syn_Zok} Z-ok",
          flush=True)


if __name__ == "__main__":
    main()
