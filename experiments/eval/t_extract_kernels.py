"""Task 2 (theorist 2026-11-28): induction kernels for tagged extraction (T).

Theorist's process: induction by network size through SAFE one-cell
removals.  For a network M (integer tagged form, D(M, b) = H) and its
critical tagged leaf v, a removal e is SAFE if D(M - e, b) = H and v is
still critical in M - e; then induction proceeds with the same H and v.

Proved observation (cheap-exact argument): an optimal network never has
a safe removal — D(M', b) = H <=> D(M', a) <= D (integer depths commute
with the ceiling shift), so a safe removal from an optimum would give a
strictly cheaper exact network.  Hence the induction must start from a
NON-optimal exact network, and the relevant pool is broad:

  POOL: every network M with D(M, b) = H at each of the 157 real
  intermediate points, every tagged leaf v critical somewhere
  (exists x: o_x = H, b_v + d_{T_x}(v) = H) but NOT in the full last
  tree (b_v + d_{T(M)}(v) < H).

For each pool member enumerate ALL valid removals and classify:
  safe / class1 (D=H, v lost) / class2 (D=H+1, v critical) /
  class3 (D=H+1, v lost), with the orthogonal flag tree_changed.

KERNEL (T): pool member with NO safe removal.  Full package per kernel:
rows, canonical base of the last tree, last tree, outputs_b, critical
outputs, prefix slacks, all removal records with transition outputs, all
critical paths of v; plus the confirming tree S (min price(S) =
B_S + E_S(b) - H over trees with D_S(b) = H, b_v + d_S(v) = H,
price <= cells(M)) with measures: path cells kept in M_S, price vs
cells(M), M_S subset of M, overlap with the last tree, leaf depth diffs.

Sanity: theorist's bounds dD <= 1, d o_{N-1} <= 1 checked over ALL
valid removals of all pool members; violations reported.

Output: intermediate_pilot/t_kernels.jsonl      (kernels with packages)
         intermediate_pilot/t_kernels_stats.jsonl (per-point counters)

Run:  ulimit -v 8388608 && .venv/bin/python -u experiments/eval/t_extract_kernels.py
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


def removals_of(rows, n):
    for x in range(1, n):
        for u in range(1, x):
            if (rows[x] >> u) & 1:
                yield u, x


def classify_removals(rows, n, b, H, v, tc, bounds):
    """All valid removals of `rows` with classes; returns (records, safe)."""
    recs = []
    safe = []
    _, outs, lev = evaluate_rows(list(rows), b)
    for u, x in removals_of(rows, n):
        rows2 = list(rows)
        rows2[x] &= ~(1 << u)
        try:
            _, outs2, _ = evaluate_rows(rows2, b)
        except ValueError:
            recs.append({"cell": [u, x], "valid": False})
            continue
        D2 = max(outs2)
        bounds["dD_max"] = max(bounds["dD_max"], int(D2 - H))
        bounds["do_max"] = max(bounds["do_max"], int(outs2[n - 1] - H))
        try:
            tree_changed = last_tree_cells(cells_of(rows2), n) != tc
        except AssertionError:
            tree_changed = True
        crit2 = any(
            outs2[y] == D2
            and b[v] + leaf_depths(tx_cells(rows2, y), n)[v] == D2
            for y in range(n))
        if D2 == H and crit2:
            cls = "safe"
            safe.append((u, x))
        elif D2 == H and not crit2:
            cls = "class1"
        elif D2 == H + 1 and crit2:
            cls = "class2"
        else:
            cls = "class3"
        recs.append({
            "cell": [u, x], "valid": True, "class": cls,
            "tree_changed": bool(tree_changed),
            "D_prime": int(D2),
            "outputs_b_prime": [int(o) for o in outs2],
        })
    return recs, safe, outs, lev


def find_S(rowsN, n, b, H, v, costN):
    """Best confirming tree S for a kernel N (price <= cost(N))."""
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
    path_cells = {c for x in crit_paths_cache["crit_x"]
                  for p in crit_paths_cache["paths_v"][str(x)]
                  for c in p if c[0] != c[1]}
    tc = crit_paths_cache["tc"]
    dT = leaf_depths(set(tc), n)
    return {
        "B_S": costS, "E_S": eS, "price": price,
        "cells": sorted(sc),
        "rows_hex": [hex(x) for x in rowsS],
        "d_S0": dS,
        "path_cells_kept": sorted(path_cells & s_cells),
        "path_cells_missed": sorted(path_cells - s_cells),
        "M_S_subset_M": bool(s_cells <= cells_of(rowsN)),
        "overlap_with_last_tree": len(sc & set(tc)) / len(sc),
        "leaf_depth_diff": [dS[i] - dT[i] for i in range(n)],
    }


crit_paths_cache = {}


def analyze_point(name, a, r, out, bounds, stats):
    from fronts.cellmap import all_networks
    from fronts import thresholds as th
    n = len(a)
    D = Fraction(r["D"])
    H = D.numerator // D.denominator
    b = tuple(H + gs.ceil_f(av - D) for av in a)
    f = int(th.equality_zone(tuple(F(x) for x in b),
                             with_witnesses=False)["f"])
    C = f - H
    tagged = sorted(v for v in range(n) if (D - a[v]).denominator == 1)
    chi = [int(v in tagged) for v in range(n)]
    s_eq = r["s_eq"]

    n_exact = 0
    n_pool = 0
    n_kernels = 0
    n_with_safe = 0
    for rows in all_networks(n):
        cost = sum(x.bit_count() - 1 for x in rows)
        if cost < C:
            continue
        try:
            _, outs, lev = evaluate_rows(list(rows), b)
        except ValueError:
            continue
        if max(outs) != H:
            continue
        n_exact += 1
        cells = cells_of(rows)
        try:
            tc = last_tree_cells(cells, n)
        except AssertionError:
            continue
        dT = leaf_depths(set(tc), n)
        cands = [v for v in tagged if b[v] + dT[v] < H]
        if not cands:
            continue
        for v in cands:
            crit_x = [y for y in range(n)
                      if outs[y] == H
                      and b[v] + leaf_depths(tx_cells(rows, y), n)[v] == H]
            if not crit_x:
                continue
            n_pool += 1
            rem_recs, safe, _, _ = classify_removals(rows, n, b, H, v, tc,
                                                     bounds)
            defm = cost + H - f
            stats["def_hist"][defm] += 1
            if safe:
                n_with_safe += 1
                continue
            n_kernels += 1
            paths = crit_paths(list(rows), lev, n)
            paths_v = {str(y): [p for p in paths[y] if p[-1] == (v, v)]
                       for y in crit_x}
            crit_paths_cache.clear()
            crit_paths_cache.update({"crit_x": crit_x, "paths_v": paths_v,
                                     "tc": tc})
            rowsT = canonical_from_cells(tc, n)
            rec = {
                "profile": name, "D": r["D"], "n": n, "H": H, "C": C,
                "f": f, "b": list(b), "chi": chi, "v": v,
                "cells_N": cost, "def": defm, "s_eq": s_eq, "q": r["q"],
                "r": r["r"],
                "network_rows_hex": [hex(x) for x in rows],
                "canonical_base_rows_hex": [hex(x) for x in rowsT],
                "last_tree": sorted(tc),
                "outputs_b": [int(o) for o in outs],
                "critical_outputs": [y for y in range(n) if outs[y] == H],
                "prefix_slacks": [int(H - o) for o in outs],
                "d_T": dT,
                "b_v_plus_d_T_v": int(b[v] + dT[v]),
                "crit_x": crit_x,
                "crit_paths_v": paths_v,
                "all_removals": rem_recs,
            }
            rec["S"] = find_S(rows, n, b, H, v, cost)
            out.write(json.dumps(rec) + "\n")
    st = {
        "profile": name, "D": r["D"], "n": n, "H": H, "C": C,
        "n_exact_at_H": n_exact, "n_pool": n_pool,
        "n_kernels": n_kernels, "n_with_safe": n_with_safe,
    }
    return st


def main():
    t0 = time.time()
    zrecs = [json.loads(l) for l in open(OUT / "zonal_certificates.jsonl")]
    by_prof = defaultdict(list)
    for r in zrecs:
        by_prof[r["profile"]].append(r)
    out = open(OUT / "t_kernels.jsonl", "w")
    bounds = {"dD_max": 0, "do_max": 0}
    stats = {"def_hist": defaultdict(int)}
    stout = open(OUT / "t_kernels_stats.jsonl", "w")
    for name, rs in by_prof.items():
        a = PROFS[name]
        for r in rs:
            st = analyze_point(name, a, r, out, bounds, stats)
            stout.write(json.dumps(st) + "\n")
            stout.flush()
        out.flush()
        print(f"{name}: {time.time() - t0:.0f}s", flush=True)
    out.close()
    stout.close()

    recs = [json.loads(l) for l in open(OUT / "t_kernels.jsonl")]
    sts = [json.loads(l) for l in open(OUT / "t_kernels_stats.jsonl")]
    lines = [
        "# Индукционные ядра для помеченного извлечения (T), широкий пул",
        "",
        f"Точек: {len(sts)}; exact-сетей (D(M,b)=H): "
        f"{sum(s['n_exact_at_H'] for s in sts)}; членов пула "
        f"(v критичен не в последнем дереве): {sum(s['n_pool'] for s in sts)}; "
        f"**ядер (нет безопасного удаления): {len(recs)}**; "
        f"с безопасным удалением: {sum(s['n_with_safe'] for s in sts)}. "
        f"Время: {time.time() - t0:.0f} с.",
        f"Оценки коллеги по всем допустимым удалениям пула: "
        f"max dD = {bounds['dD_max']} (<=1?), max d o_{{N-1}} = "
        f"{bounds['do_max']} (<=1?)",
        "",
        "def-гистограмма членов пула: "
        + json.dumps({str(k): v for k, v in sorted(
            stats['def_hist'].items())}, ensure_ascii=False),
        "",
        "## Ядра",
    ]
    for r in recs[:40]:
        s = r.get("S")
        lines.append(
            f"- {r['profile']} D={r['D']} v={r['v']} cells_N={r['cells_N']} "
            f"def={r['def']} q={r['q']} "
            f"S={'price=%d B_S=%d E_S=%d subset=%s ov=%.2f' % (s['price'], s['B_S'], s['E_S'], s['M_S_subset_M'], s['overlap_with_last_tree']) if s else 'NONE'}")
    (OUT / "t_kernels_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:20]))


if __name__ == "__main__":
    main()
