"""Task 1 (corrected): zero-slack lift search.

Theorist's definitions (2026-11-28, corrected):
  C := f(b) - H                       (f = Snir f of the INTEGER profile)
  zero-slack trees T:  E_T(b) = H, D_T(b) = H - r, B_T = C + r, r >= 1
      (then def(M_T,b) = B_T + H - f(b) = r and gap = H - D_T(b) = r)
  marked leaf v: critical in the tree T_x of SOME output x with o_x = H:
      b_v + depth_{T_x}(v) = H                      (NOT depth in the last tree)
  control equality (sanity): b_v + depth_T(v) = H - r for the LAST tree T.

Witness S (single marking chi_v):
  weak (3):  D_S(b) = H, b_v + d_S(v) = H, B_S + E_S(b) - H <= B_T
  strong(4): weak + E_S(b) = H, d_S(0) >= d_T(0)

Witness selection: min (B_S + E_S - H), then max d_S(0), then min
structural distance (BFS over the ordered-tree rotation graph, cap 6).

Pools:
  (a) the 157 real intermediate points (b, H) -- cross-check C == c_max - j;
  (b) synthetic integer lattices, N <= 6 exhaustive over sorted profiles
      with entries 0..3, H in [max(b)+1, f(b)-(n-1)].

Per witness save: d_T, d_S, per-leaf depth diffs, root splits, E_T, E_S,
rotation sequence when short.

    ulimit -v 8388608 && .venv/bin/python -u \
        experiments/eval/lift_search.py
"""
from __future__ import annotations

import json
import random
import sys
import time
from fractions import Fraction
from pathlib import Path

import json as _json
_json.JSONEncoder.default = lambda self, o: (
    str(o) if isinstance(o, Fraction) else _json.JSONEncoder.default(self, o))

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")

from fronts.cellmap.model import F, evaluate_rows, tree_to_rows
from fronts import thresholds as th
from tree_hypothesis import gen_trees
from tree_hypothesis_dense import profiles_for
from intermediate_pilot import pilot_profiles

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")


# --------------------------------------------------------------- helpers

def cells_of_tree(t, lo, hi, acc):
    if t is None:
        return
    k, L, R = t
    acc.add((lo, hi))
    cells_of_tree(L, lo, k - 1, acc)
    cells_of_tree(R, k, hi, acc)


def leaf_depths(cells, n):
    d = [0] * n
    for u, v in cells:
        for x in range(u, v + 1):
            d[x] += 1
    return d


def root_split(t):
    return None if t is None else t[0]


def canonical(cells, n, b):
    per_row = [set() for _ in range(n)]
    for u, v in cells:
        per_row[v].add((u, v))
    rows = tree_to_rows(n, per_row)
    cost, outputs, levels = evaluate_rows(rows, b)
    return cost, outputs, levels


def tx_cells(rows, x):
    """Cells of the top-combination tree of output x."""
    cells = set()
    stack = [(0, x)]
    while stack:
        u, xx = stack.pop()
        if u == xx:
            continue
        srcs = sorted(s for s in range(xx + 1) if (rows[xx] >> s) & 1
                      and s >= u)
        for i in range(len(srcs) - 1):
            yi, z = srcs[i], srcs[i + 1]
            cells.add((yi, xx))
            if z - 1 > yi:
                stack.append((yi, z - 1))
    return cells


def rotations(t, lo, hi):
    """All trees one rotation away, as (shape, lo, hi) triples."""
    if t is None:
        return []
    k, L, R = t
    out = []
    if R is not None:
        rk, rL, rR = R
        # right rotation at this node: (k,L,(rk,rL,rR)) -> (rk,(k,L,rL),rR)
        out.append(((rk, (k, L, rL), rR), lo, hi))
        for nt, nlo, nhi in rotations(R, k, hi):
            out.append(((k, L, nt), lo, hi))
    if L is not None:
        lk, lL, lR = L
        # left rotation: (k,(lk,lL,lR),R) -> (lk,lL,(k,lR,R))
        out.append(((lk, lL, (k, lR, R)), lo, hi))
        for nt, nlo, nhi in rotations(L, lo, k - 1):
            out.append(((k, nt, R), lo, hi))
    return out


def rot_distance(T, S, n, cap=6):
    """BFS distance in the rotation graph; None if beyond cap."""
    if T == S:
        return 0, []
    T0 = (T, 0, n - 1)
    prev = {T0: None}
    frontier = [T0]
    for dist in range(1, cap + 1):
        nxt = []
        for node in frontier:
            t, lo, hi = node
            for nt, nlo, nhi in rotations(t, lo, hi):
                key = (nt, nlo, nhi)
                if key not in prev:
                    prev[key] = node
                    if nt == S:
                        seq = []
                        cur = key
                        while prev[cur] is not None:
                            seq.append(cur[0])
                            cur = prev[cur]
                        seq.reverse()
                        return dist, seq
                    nxt.append(key)
        frontier = nxt
        if not frontier:
            break
    return None, None


# ------------------------------------------------------------- instance

def run_instance(tag, b, H, n, extra=None):
    b = tuple(int(x) for x in b)
    f = th.equality_zone(tuple(F(x) for x in b), with_witnesses=False)["f"]
    C = f - H
    shapes = gen_trees(0, n - 1)
    recs = []
    for t in shapes:
        cells = set()
        cells_of_tree(t, 0, n - 1, cells)
        cost, outputs, _ = canonical(cells, n, b)
        eT, dT = max(outputs), outputs[n - 1]
        if eT != H or dT >= H:
            continue
        r = H - dT
        if r < 1 or cost != C + r:
            continue
        # zero-slack tree found
        dT0 = leaf_depths(cells, n)
        # marked leaves: critical in T_x of some output x at level H
        marked = set()
        per_row = [set() for _ in range(n)]
        for u, v in cells:
            per_row[v].add((u, v))
        rows = tree_to_rows(n, per_row)
        for x in range(n):
            if outputs[x] != H:
                continue
            xc = tx_cells(rows, x)
            dd = leaf_depths(xc, n)
            for v in range(n):
                if b[v] + dd[v] == H:
                    marked.add(v)
        for v in sorted(marked):
            control_ok = (b[v] + dT0[v] == H - r)
            best_weak = best_strong = None
            for s in shapes:
                sc = set()
                cells_of_tree(s, 0, n - 1, sc)
                costS, outS, _ = canonical(sc, n, b)
                dS = outS[n - 1]
                if dS != H:
                    continue
                dS0 = leaf_depths(sc, n)
                if b[v] + dS0[v] != H:
                    continue
                eS = max(outS)
                weak_ok = (costS + eS - H) <= cost
                strong_ok = weak_ok and eS == H and dS0[0] >= dT0[0]
                key = (costS + eS - H, -dS0[0])
                price = int(costS + eS - H)
                if weak_ok and (best_weak is None or key < best_weak[0]):
                    best_weak = (key, s, sc, costS, eS, dS0)
                if strong_ok and (best_strong is None or key < best_strong[0]):
                    best_strong = (key, s, sc, costS, eS, dS0)
            rec = {
                "tag": tag, "n": n, "b": list(b), "H": H, "f": int(f),
                "C": int(C), "r": int(r), "v": v,
                "control_b_v_plus_dT": int(b[v] + dT0[v]),
                "control_ok": bool(control_ok),
                "T": {"cells": sorted(cells), "B_T": cost,
                      "E_T": int(eT), "d_T0": dT0,
                      "root_split": root_split(t)},
                "weak": None, "strong": None,
            }
            if extra:
                rec.update(extra)
            for nm, bst in (("weak", best_weak), ("strong", best_strong)):
                if bst is None:
                    continue
                key, s, sc, costS, eS, dS0 = bst
                dist, seq = rot_distance(t, s, n)
                rec[nm] = {
                    "cells": sorted(sc), "B_S": costS, "E_S": int(eS),
                    "price": price, "d_S0": dS0,
                    "root_split": root_split(s),
                    "leaf_depth_diff": [dS0[i] - dT0[i] for i in range(n)],
                    "rot_dist": dist,
                    "rot_seq": seq if (dist is not None and dist <= 4) else None,
                }
            recs.append(rec)
    return recs


def main():
    t0 = time.time()
    out = open(OUT / "lift_search.jsonl", "w")

    # ---- pool (a): the 157 real points ----
    zrecs = [json.loads(l) for l in open(OUT / "zonal_certificates.jsonl")]
    rng = random.Random(20261205)
    profs = {}
    for nn in (8, 7, 6):
        for seed in range(6):
            for fam, a in profiles_for(nn, rng):
                profs[f"n{nn}_{fam}_s{seed}"] = tuple(F(x) for x in a)
    for name, a in pilot_profiles():
        profs[name] = tuple(F(x) for x in a)
    profs["colleague_d1prime"] = (F(0), F("3/2"), F(8), F("9/2"), F(7),
                                  F(1), F("15/2"), F(5))
    from collections import defaultdict
    by_prof = defaultdict(list)
    for r in zrecs:
        by_prof[r["profile"]].append(r)

    def ceil_f(x):
        return -((-x.numerator) // x.denominator)

    n_a = 0
    for name, rs in by_prof.items():
        a = profs[name]
        n = len(a)
        for r in rs:
            D = Fraction(r["D"])
            H = D.numerator // D.denominator
            b = tuple(H + ceil_f(av - D) for av in a)
            extra = {"pool": "real", "profile": name, "D": r["D"],
                     "s_eq": r["s_eq"], "q": r["q"],
                     "C_expected": r["s_eq"]}  # c_max - j context
            recs = run_instance(f"{name} D={r['D']}", b, H, n, extra)
            for rec in recs:
                out.write(json.dumps(rec) + "\n")
                n_a += 1
        out.flush()
        print(f"pool(a) {name}: +{n_a} records ({time.time()-t0:.0f}s)",
              flush=True)

    # ---- pool (b): synthetic integer lattices, N <= 6 ----
    n_b = 0
    for n in (4, 5, 6):
        def gen_profiles(k, lo, hi_max):
            if k == 0:
                yield ()
            else:
                for v in range(lo, hi_max + 1):
                    for rest in gen_profiles(k - 1, v, hi_max):
                        yield (v,) + rest
        for b in gen_profiles(n, 0, 3):
            f = th.equality_zone(tuple(F(x) for x in b),
                                 with_witnesses=False)["f"]
            for H in range(max(b) + 1, int(f) - (n - 1) + 1):
                recs = run_instance(f"synth_n{n}_b{'-'.join(map(str, b))}",
                                    b, H, n,
                                    {"pool": "synth"})
                for rec in recs:
                    out.write(json.dumps(rec) + "\n")
                    n_b += 1
        out.flush()
        print(f"pool(b) n={n}: +{n_b} records ({time.time()-t0:.0f}s)",
              flush=True)
    out.close()
    print(f"DONE pool(a)={n_a} pool(b)={n_b} total {time.time()-t0:.0f}s",
          flush=True)


if __name__ == "__main__":
    main()
