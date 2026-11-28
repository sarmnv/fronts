"""Zonal certificates for s_=(D) = q(a,D) on intermediate points.

Per the theorist's follow-up (2026-11-28), for every reachable
intermediate point D (all 42 dense + pilot profiles, N=6..8):

LOWER bound direction  s_=(D) >= q(a,D):
  - is the last output critical in EVERY optimal network?
    (else its last tree has D_T < D and the tree bound does not apply);
  - per-tree sensitivity: gamma_T >= K_T = ceil(E_T - D) for every
    q-minimizer (and every tree with D_T = D at the 5 known
    counterexample points) -- the one-cell-one-delay-step lemma
    tested exhaustively.

UPPER bound direction  s_=(D) <= q(a,D):
  - gamma_T computed by exact superset enumeration
    (min extra cells over ALL networks M >= M_T with D(M,a) = D);
  - the augmented witness network is saved (rows + replay);
  - exists tree with B_T + gamma_T == q(a,D)?

Deep dumps for the 5 augmentation-only counterexample points:
  profile, ALL q-minimizers, canonical outputs, added cells X,
  final augmented networks with replay; criticality of all optimal
  networks.

Pair analysis (real16 s2: 77/16 & 93/16; real16 s4: 41/8 & 49/8):
  do the neighbouring points share structure (same last tree, cell
  additions, one witness serving both delays)?

    ulimit -v 8388608 && .venv/bin/python -u \
        experiments/eval/zonal_certificates.py
"""
from __future__ import annotations

import json
import random
import time
from fractions import Fraction
from pathlib import Path

from fronts.cellmap.model import F, ceil_fraction, evaluate_rows
from fronts.cellmap import all_networks
from fronts.classify import classify

from tree_hypothesis import gen_trees, tree_level, left_depth, \
    canonical_rows, cellmask
from tree_hypothesis_dense import profiles_for
from intermediate_pilot import pilot_profiles

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")

DEEP = {  # the 5 augmentation-only counterexample points
    ("n7_randq_s4", "57/7"),
    ("n6_real16_s2", "77/16"),
    ("n6_real16_s2", "93/16"),
    ("n6_real16_s4", "41/8"),
    ("n6_real16_s4", "49/8"),
}
PAIRS = {
    "n6_real16_s2": ("77/16", "93/16"),
    "n6_real16_s4": ("41/8", "49/8"),
}


def cells_of(rows):
    return frozenset((y, x) for x, r in enumerate(rows)
                     for y in range(x + 1) if (r >> y) & 1)


def analyze(name, a, trees_by_n, fh):
    a = tuple(F(x) for x in a)
    n = len(a)
    zm = classify(a)
    lattice = zm.equality_lattice
    if n not in trees_by_n:
        trees_by_n[n] = gen_trees(0, n - 1)

    nets = []           # (mask, cost, delay, rows, outputs)
    by_delay = {}
    for rows in all_networks(n):
        cost, outputs, _ = evaluate_rows(list(rows), a)
        d = max(outputs)
        cells = cells_of(rows)
        nets.append((cellmask(cells, n), cost, d, rows, outputs))
        by_delay.setdefault(d, []).append((rows, cost, outputs))

    candidates = set()
    for d_lo, d_hi in zip(lattice, lattice[1:]):
        for v in range(n):
            for k in range(n):
                d = a[v] + k
                if d_lo < d < d_hi:
                    candidates.add(d)
    spec = set(zm.delays)

    tree_data = []
    for t in trees_by_n[n]:
        dT = tree_level(t, a, 0, n - 1)
        bT = 2 * n - 2 - left_depth(t)
        rowsT, cellsT = canonical_rows(t, n)
        _, outT, _ = evaluate_rows(rowsT, a)
        tree_data.append((dT, bT, max(outT), rowsT, cellsT, t))

    deep_out = {}
    for D in sorted(candidates):
        if D not in spec:
            continue
        s_eq = min(c for _, c, _ in by_delay[D])
        opt = [(rows, outputs) for rows, c, outputs in by_delay[D]
               if c == s_eq]
        all_crit = all(outputs[n - 1] == D for _, outputs in opt)

        tD = [td for td in tree_data if td[0] == D]
        if not tD:
            continue
        q = min(td[1] + ceil_fraction(td[2] - D) for td in tD)
        qmins = [td for td in tD
                 if td[1] + ceil_fraction(td[2] - D) == q]
        gmin_list = []
        upper_ok = False
        for dT, bT, eT, rowsT, cellsT, t in qmins:
            K = ceil_fraction(eT - D)
            base = cellmask(cellsT, n)
            best = None
            for mask, cost, d, rows, _ in nets:
                if d == D and (mask & base) == base \
                        and (best is None or cost < best[0]):
                    best = (cost, rows)
            gamma = best[0] - bT if best else None
            gmin_list.append({
                "B_T": bT, "E_T": str(eT), "K_T": K, "gamma": gamma,
                "canonical_outputs": None, "X_cells": None,
                "witness_rows_hex": None, "witness_cost": None,
            })
            if gamma is not None:
                xcells = sorted(
                    cells_of(best[1]) - cells_of(rowsT))
                gmin_list[-1]["canonical_outputs"] = [
                    str(o) for o in evaluate_rows(rowsT, a)[1]]
                gmin_list[-1]["X_cells"] = [(u, v) for u, v in xcells]
                gmin_list[-1]["witness_rows_hex"] = [
                    hex(r) for r in best[1]]
                gmin_list[-1]["witness_cost"] = best[0]
                if bT + gamma == q:
                    upper_ok = True
        rec = {
            "profile": name, "n": n, "D": str(D),
            "s_eq": s_eq, "q": q, "q_eq_s": q == s_eq,
            "j": int(D - zm.d_eq), "x": str(D - (zm.d_eq + int(D - zm.d_eq))),
            "r": s_eq - (zm.c_max - int(D - zm.d_eq)),
            "n_opt": len(opt), "all_opt_last_critical": all_crit,
            "n_qmin": len(qmins),
            "lower_ok": all_crit and all(
                g["gamma"] is None or g["gamma"] >= g["K_T"]
                for g in gmin_list),
            "upper_ok": upper_ok,
            "qmin_detail": gmin_list,
        }
        fh.write(json.dumps(rec) + "\n")
        fh.flush()

        if (name, str(D)) in DEEP:
            deep_out[str(D)] = {
                "profile_vals": [str(v) for v in a],
                "s_eq": s_eq, "q": q, "r": rec["r"], "x": rec["x"],
                "optimal_networks": [{
                    "rows_hex": [hex(r) for r in rows],
                    "outputs": [str(o) for o in outputs],
                    "last_critical": outputs[n - 1] == D,
                } for rows, outputs in opt],
                "qmin_detail": gmin_list,
            }
    if deep_out:
        p = OUT / f"zonal_deep_{name}.json"
        p.write_text(json.dumps(deep_out, indent=1))
        print(f"  deep dump -> {p.name}", flush=True)

    # pair analysis
    if name in PAIRS:
        d1, d2 = PAIRS[name]
        pair = {}
        for ds in (d1, d2):
            D = Fraction(ds)
            s_eq = min(c for _, c, _ in by_delay[D])
            pair[ds] = {
                "s_eq": s_eq,
                "opt": sorted(
                    tuple(sorted((u, v) for v, r in enumerate(rows)
                                 for u in range(v + 1) if (r >> u) & 1))
                    for rows, c, _ in by_delay[D] if c == s_eq),
            }
        common = set(pair[d1]["opt"]) & set(pair[d2]["opt"])
        lt1 = {self_last_tree(o, n) for o in pair[d1]["opt"]}
        lt2 = {self_last_tree(o, n) for o in pair[d2]["opt"]}
        pair_summary = {
            "profile": name, "D1": d1, "D2": d2,
            "n_opt_1": len(pair[d1]["opt"]), "n_opt_2": len(pair[d2]["opt"]),
            "common_optimal_networks": len(common),
            "distinct_last_trees_1": len(lt1),
            "distinct_last_trees_2": len(lt2),
            "common_last_trees": len(lt1 & lt2),
        }
        (OUT / f"zonal_pair_{name}.json").write_text(
            json.dumps({"summary": pair_summary, "pair": {
                k: {kk: ([list(c) for c in vv] if kk == "opt" else vv)
                    for kk, vv in v.items()} for k, v in pair.items()}
            }, indent=1))
        print(f"  pair -> {pair_summary}", flush=True)
    return True


def self_last_tree(cells, n):
    """Cells (u,v) of the top combination of output n-1, from a cell set."""
    cells = set(cells)
    out = set()
    stack = [(0, n - 1)]
    while stack:
        u, x = stack.pop()
        if u == x:
            continue
        # chain of row x restricted to sources >= u
        srcs = sorted(uu for uu, vv in cells if vv == x and uu >= u)
        for i in range(len(srcs) - 1):
            yi, z = srcs[i], srcs[i + 1]
            out.add((yi, x))
            if z - 1 > yi:
                stack.append((yi, z - 1))
    return frozenset(out)


def main():
    t0 = time.time()
    trees_by_n = {}
    rng = random.Random(20261205)
    n_reach = 0
    with open(OUT / "zonal_certificates.jsonl", "w") as fh:
        for n in (8, 7, 6):
            for seed in range(6):
                for fam, a in profiles_for(n, rng):
                    analyze(f"n{n}_{fam}_s{seed}", a, trees_by_n, fh)
                    n_reach += 1
                    print(f"n{n}_{fam}_s{seed} done "
                          f"({time.time()-t0:.0f}s)", flush=True)
        for name, a in pilot_profiles():
            analyze(name, a, trees_by_n, fh)
            print(f"{name} done ({time.time()-t0:.0f}s)", flush=True)
    print(f"DONE {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
