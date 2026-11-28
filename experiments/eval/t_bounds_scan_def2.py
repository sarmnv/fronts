"""Bounds scan: find explicit violations of dD <= 1 / d o_{N-1} <= 1.

The full kernel run (t_extract_kernels.py) observed max dD = 2 and
max d o_{N-1} = 2 over all valid removals of the (T) pool.  The theorist's
bounds were believed proved; this scan harvests concrete counterexample
removals with full replay packages for adjudication.

Same pool filter as t_extract_kernels (exact networks D(M, b) = H at the
157 real intermediate points; tagged v critical somewhere but not in the
last tree).  For every valid removal with D(M', b) - H >= 2 or
o_{N-1}(M', b) - H >= 2 save: the removal, both output vectors, the last
tree before/after, def, and the a-world replay check D(M', a) vs D.

Stops after MAX_VIOLATIONS are collected (or when the points are done).

Output: intermediate_pilot/t_bounds_violations_def2.jsonl

Run:  ulimit -v 8388608 && .venv/bin/python -u experiments/eval/t_bounds_scan.py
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
from check_lemma_L import last_tree_cells, cells_of
from realized_triples import PROFS
from lift_search import leaf_depths, tx_cells
import gstep_search as gs

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")
MAX_VIOLATIONS = 10


def scan_point(name, a, r, out, t0, budget, cov):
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
    found = 0
    for rows in all_networks(n):
        if budget[0] >= MAX_VIOLATIONS:
            return found
        cost = sum(x.bit_count() - 1 for x in rows)
        if cost < C:
            continue
        try:
            _, outs, _ = evaluate_rows(list(rows), b)
        except ValueError:
            continue
        if max(outs) != H:
            continue
        cov["exact_at_H"] += 1
        cells = cells_of(rows)
        try:
            tc = last_tree_cells(cells, n)
        except AssertionError:
            continue
        dT = leaf_depths(set(tc), n)
        cands = [v for v in tagged if b[v] + dT[v] < H]
        if not cands:
            continue
        if cost + H - f > 2:
            continue
        pool_member = False
        for v in cands:
            if any(outs[y] == H
                   and b[v] + leaf_depths(tx_cells(rows, y), n)[v] == H
                   for y in range(n)):
                pool_member = True
                break
        if not pool_member:
            continue
        cov["pool_members"] += 1
        for u, x in removals(rows, n):
            rows2 = list(rows)
            rows2[x] &= ~(1 << u)
            try:
                _, outs2, _ = evaluate_rows(rows2, b)
            except ValueError:
                continue
            dD = int(max(outs2) - H)
            do = int(outs2[n - 1] - outs[n - 1])
            cov["removals_checked"] += 1
            if dD < 2 and do < 2:
                continue
            try:
                tc2 = last_tree_cells(cells_of(rows2), n)
                tree_changed = tc2 != tc
            except AssertionError:
                tc2 = None
                tree_changed = True
            # a-world replay of the same removal
            rows2a = list(rows)
            rows2a[x] &= ~(1 << u)
            _, outs2a, _ = evaluate_rows(rows2a, a)
            _, outsa, _ = evaluate_rows(list(rows), a)
            rec = {
                "profile": name, "D": r["D"], "n": n, "H": H, "C": C,
                "f": f, "b": list(b), "v": v, "cells_M": cost,
                "def": cost + H - f,
                "removal": [u, x],
                "dD": dD, "do_last": do,
                "network_rows_hex": [hex(z) for z in rows],
                "last_tree": sorted(tc),
                "last_tree_after": sorted(tc2) if tc2 else None,
                "tree_changed": bool(tree_changed),
                "outputs_b": [int(o) for o in outs],
                "outputs_b_after": [int(o) for o in outs2],
                "D_a_before": str(max(outsa)),
                "D_a_after": str(max(outs2a)),
            }
            out.write(json.dumps(rec) + "\n")
            out.flush()
            budget[0] += 1
            found += 1
    return found


def removals(rows, n):
    for x in range(1, n):
        for u in range(1, x):
            if (rows[x] >> u) & 1:
                yield u, x


def main():
    t0 = time.time()
    zrecs = [json.loads(l) for l in open(OUT / "zonal_certificates.jsonl")]
    by_prof = defaultdict(list)
    for r in zrecs:
        by_prof[r["profile"]].append(r)
    out = open(OUT / "t_bounds_violations_def2.jsonl", "w")
    budget = [0]
    cov = {"points": 0, "exact_at_H": 0, "pool_members": 0,
           "removals_checked": 0}
    for name, rs in by_prof.items():
        a = PROFS[name]
        for r in rs:
            scan_point(name, a, r, out, t0, budget, cov)
        print(f"{name}: violations={budget[0]} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if budget[0] >= MAX_VIOLATIONS:
            break
    out.close()
    cov["violations"] = budget[0]
    cov["wall_s"] = int(time.time() - t0)
    with open(OUT / "t_bounds_def2_summary.json", "w") as fh:
        json.dump(cov, fh, indent=1)
    print(f"DONE violations={budget[0]} cov={cov} {time.time() - t0:.0f}s",
          flush=True)


if __name__ == "__main__":
    main()
