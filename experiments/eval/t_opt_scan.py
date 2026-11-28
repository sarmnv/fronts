"""Optimal-base scan for lemma (T_opt) (theorist 2026-11-28).

Theorist's narrowing: the kernel data prove "nonoptimal kernel extraction"
(p_H(S) < cells(N)); the open base case of (T) is an OPTIMAL tagged exact
network M (cells(M) = s_= = C + r, i.e. def = r in the b-world) whose
critical tagged leaf v is NOT critical in the full last tree.  For such M
only a NON-STRICT certificate can exist: p_H(S) <= cells(M) (strict would
contradict optimality via fixed-tree augmentation).

This scan: for every real intermediate point, enumerate the OPTIMAL
networks (cost == s_=, D(M, a) = D), take every tagged leaf v critical
somewhere (exists x: o_x(M, b) = H, b_v + d_{T_x}(v) = H) but not in the
last tree (b_v + d_{T(M)}(v) < H), and record:
  - the full member record (rows, b, chi, last tree, outputs, paths),
  - whether any SAFE removal exists (kernel status among optima),
  - the best confirming tree S with the NON-STRICT budget price <= cells(M)
    (min price = B_S + E_S(b) - H over trees with D_S(b) = H,
    b_v + d_S(v) = H), with the standard S measures.

Also: full removal classification per member (theorist's lem:remjump only
needs ONE bounded removal; per-removal bounds at def=r are reported).

Output: intermediate_pilot/t_opt_scan.jsonl (members; empty file means
the optimal base case does not occur on the 157 points)

Run:  ulimit -v 8388608 && .venv/bin/python -u experiments/eval/t_opt_scan.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import json as _json
_json.JSONEncoder.default = lambda self, o: (
    str(o) if isinstance(o, Fraction) else _json.JSONEncoder.default(self, o))

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")

from fronts.cellmap.model import F, evaluate_rows
from check_lemma_L import last_tree_cells, cells_of, canonical_from_cells
from realized_triples import PROFS, crit_paths
from tree_hypothesis import gen_trees
from lift_search import leaf_depths, cells_of_tree, tx_cells
import gstep_search as gs

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")

COV = {}


def analyze_profile(name, a, rs, out, t0):
    from fronts.cellmap import all_networks
    from fronts import thresholds as th
    n = len(a)
    nets = []
    for rows in all_networks(n):
        cost, outputs, _ = evaluate_rows(list(rows), a)
        nets.append((rows, cost, outputs))
    n_members = 0
    cov = {"points": 0, "opt_total": 0, "opt_tagged_crit": 0}
    for r in rs:
        D = Fraction(r["D"])
        H = D.numerator // D.denominator
        b = tuple(H + gs.ceil_f(av - D) for av in a)
        f = int(th.equality_zone(tuple(F(x) for x in b),
                                 with_witnesses=False)["f"])
        C = f - H
        tagged = sorted(v for v in range(n) if (D - a[v]).denominator == 1)
        chi = [int(v in tagged) for v in range(n)]
        s_eq = r["s_eq"]
        cov["points"] += 1
        for rows, cost, outputs in nets:
            if cost != s_eq or max(outputs) != D:
                continue
            cov["opt_total"] += 1
            _, outs_b, lev_b = evaluate_rows(list(rows), b)
            cells = cells_of(rows)
            try:
                tc = last_tree_cells(cells, n)
            except AssertionError:
                continue
            dT = leaf_depths(set(tc), n)
            if any(b[v] + dT[v] == H for v in tagged):
                cov["opt_tagged_crit"] += 1
            cands = [v for v in tagged if b[v] + dT[v] < H]
            if not cands:
                continue
            for v in cands:
                crit_x = [y for y in range(n)
                          if outs_b[y] == H
                          and b[v] + leaf_depths(tx_cells(rows, y), n)[v]
                          == H]
                if not crit_x:
                    continue
                n_members += 1
                rem_recs = []
                n_safe = 0
                for u, x in removals(rows, n):
                    rows2 = list(rows)
                    rows2[x] &= ~(1 << u)
                    try:
                        _, outs2, _ = evaluate_rows(rows2, b)
                    except ValueError:
                        rem_recs.append({"cell": [u, x], "valid": False})
                        continue
                    D2 = max(outs2)
                    try:
                        tree_changed = (
                            last_tree_cells(cells_of(rows2), n) != tc)
                    except AssertionError:
                        tree_changed = True
                    crit2 = any(
                        outs2[y] == D2
                        and b[v] + leaf_depths(tx_cells(rows2, y), n)[v]
                        == D2
                        for y in range(n))
                    if D2 == H and crit2:
                        cls = "safe"
                        n_safe += 1
                    elif D2 == H and not crit2:
                        cls = "class1"
                    elif D2 == H + 1 and crit2:
                        cls = "class2"
                    else:
                        cls = "class3"
                    rem_recs.append({
                        "cell": [u, x], "valid": True, "class": cls,
                        "tree_changed": bool(tree_changed),
                        "D_prime": int(D2),
                        "outputs_b_prime": [int(o) for o in outs2],
                    })
                paths = crit_paths(list(rows), lev_b, n)
                paths_v = {str(y): [p for p in paths[y] if p[-1] == (v, v)]
                           for y in crit_x}
                rowsT = canonical_from_cells(tc, n)
                rec = {
                    "profile": name, "D": r["D"], "n": n, "H": H, "C": C,
                    "f": f, "b": list(b), "chi": chi, "v": v,
                    "cells_M": cost, "def": cost + H - f, "r": r["r"],
                    "s_eq": s_eq, "q": r["q"],
                    "network_rows_hex": [hex(x) for x in rows],
                    "canonical_base_rows_hex": [hex(x) for x in rowsT],
                    "last_tree": sorted(tc),
                    "outputs_b": [int(o) for o in outs_b],
                    "critical_outputs": [y for y in range(n)
                                         if outs_b[y] == H],
                    "prefix_slacks": [int(H - o) for o in outs_b],
                    "d_T": dT,
                    "b_v_plus_d_T_v": int(b[v] + dT[v]),
                    "crit_x": crit_x,
                    "crit_paths_v": paths_v,
                    "all_removals": rem_recs,
                    "n_safe": n_safe,
                    "kernel": n_safe == 0,
                    "S": find_S(rows, n, b, H, v, cost, tc, crit_x,
                                paths_v, dT),
                }
                out.write(json.dumps(rec) + "\n")
    COV[name] = cov
    return n_members


def removals(rows, n):
    for x in range(1, n):
        for u in range(1, x):
            if (rows[x] >> u) & 1:
                yield u, x


def find_S(rowsN, n, b, H, v, costN, tc, crit_x, paths_v, dT):
    """Best confirming tree S, NON-STRICT budget price <= cost(N)."""
    best = None
    for tS in gen_trees(0, n - 1):
        sc = set()
        cells_of_tree(tS, 0, n - 1, sc)
        rowsS, costS, outS, _ = gs.canon(sc, n, b)
        if outS[n - 1] != H:
            continue
        dS = leaf_depths(sc, n)
        if b[v] + dS[v] != H:
            continue
        price = costS + int(max(outS)) - H
        if price > costN:
            continue
        key = (price, -dS[0])
        if best is None or key < best[0]:
            best = (key, frozenset(sc), costS, int(max(outS)), dS, rowsS)
    if best is None:
        return None
    _, sc, costS, eS, dS, rowsS = best
    price = costS + eS - H
    s_cells = cells_of(rowsS)
    path_cells = {c for x in crit_x for p in paths_v[str(x)]
                  for c in p if c[0] != c[1]}
    return {
        "B_S": costS, "E_S": eS, "price": price,
        "strict": price < costN,
        "cells": sorted(sc),
        "rows_hex": [hex(x) for x in rowsS],
        "d_S0": dS,
        "path_cells_kept": sorted(path_cells & s_cells),
        "path_cells_missed": sorted(path_cells - s_cells),
        "M_S_subset_M": bool(s_cells <= cells_of(rowsN)),
        "overlap_with_last_tree": len(sc & set(tc)) / len(sc),
        "leaf_depth_diff": [dS[i] - dT[i] for i in range(n)],
    }


def main():
    t0 = time.time()
    zrecs = [json.loads(l) for l in open(OUT / "zonal_certificates.jsonl")]
    by_prof = defaultdict(list)
    for r in zrecs:
        by_prof[r["profile"]].append(r)
    out = open(OUT / "t_opt_scan.jsonl", "w")
    total = 0
    for name, rs in by_prof.items():
        total += analyze_profile(name, PROFS[name], rs, out, t0)
        out.flush()
        print(f"{name}: opt members={total} ({time.time() - t0:.0f}s)",
              flush=True)
    out.close()
    recs = [json.loads(l) for l in open(OUT / "t_opt_scan.jsonl")]
    cov_all = {
        "points": sum(c["points"] for c in COV.values()),
        "opt_total": sum(c["opt_total"] for c in COV.values()),
        "opt_tagged_crit": sum(c["opt_tagged_crit"] for c in COV.values()),
        "members": len(recs),
    }
    with open(OUT / "t_opt_summary.json", "w") as fh:
        json.dump(cov_all, fh, indent=1)
    lines = [
        "# Оптимальная база (T): сети с def == r и v вне последнего дерева",
        "",
        f"Проверено оптимальных сетей: {cov_all['opt_total']} "
        f"(из них с tagged-критичным листом в последнем дереве: "
        f"{cov_all['opt_tagged_crit']}), точек: {cov_all['points']}.",
        f"Членов найдено: {len(recs)}. Время: {time.time() - t0:.0f} с.",
    ]
    for r in recs[:40]:
        s = r.get("S")
        lines.append(
            f"- {r['profile']} D={r['D']} v={r['v']} cells={r['cells_M']} "
            f"r={r['r']} kernel={r['kernel']} "
            f"S={'price=%d strict=%s subset=%s' % (s['price'], s['strict'], s['M_S_subset_M']) if s else 'NONE'}")
    (OUT / "t_opt_scan_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:15]))


if __name__ == "__main__":
    main()
