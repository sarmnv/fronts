"""Five augmentation-only cases: full dump in the integer-reduction frame.

Per the theorist's request (item 5 of the follow-up), for each of the
five counterexample points (profile, D):

- profile a; rounded profile b_v = H + ceil(a_v - D); marks chi_v;
- j, x, C, H, K for every q-minimizer tree T;
- identity checks: o_x(M,b) == H + ceil(o_x(M,a) - D) on M_T, M_j,
  M_{j+1}; E_T(b) == H + K_T;
- lattice witnesses M_j, M_j+1 (rows, sizes, delays, outputs);
- per q-minimizer: tree cells, d_T(0), B_T, D_T, E_T(a), E_T(b),
  canonical outputs (on a and on b), exceeding outputs with a critical
  path (cells), augmentation X, witness rows, witness outputs,
  per-step outputs while adding X cells one by one;
- all optimal networks at D with criticality flags.

Output: experiments/eval/intermediate_pilot/five_cases_dump.json
"""
from __future__ import annotations

import json
import random
from fractions import Fraction
from pathlib import Path

from fronts.cellmap.model import F, ceil_fraction, evaluate_rows
from fronts.cellmap import all_networks
from fronts.classify import classify
from fronts.build import equality_front

from tree_hypothesis import gen_trees, tree_level, left_depth, \
    canonical_rows
from tree_hypothesis_dense import profiles_for

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")
CASES = {
    ("n7_randq_s4", "57/7"),
    ("n6_real16_s2", "77/16"),
    ("n6_real16_s2", "93/16"),
    ("n6_real16_s4", "41/8"),
    ("n6_real16_s4", "49/8"),
}


def crit_paths(rows, levels, a):
    """All critical paths per output: sequences of cells (u, v)."""
    n = len(rows)
    paths = {}

    def walk(x, y):
        srcs = [s for s in range(x + 1) if (rows[x] >> s) & 1 and s >= y]
        z = srcs[1] if len(srcs) > 1 else None
        cell_level = levels[x][y]
        if z is None or srcs[0] == x:
            return [[(y, x)]]
        left = levels[x][z]          # chain over [z, x]
        right = levels[z - 1][y]     # tree over [y, z-1]
        out = []
        if left >= right:
            for p in walk(x, z):
                out.append([(y, x)] + p)
        if right >= left:
            for p in walk(z - 1, y):
                out.append([(y, x)] + p)
        return out

    for x in range(n):
        paths[x] = walk(x, 0)
    return paths


def legalize_step(rows, cell):
    from fronts.cellmap.model import legalize
    r = list(rows)
    u, v = cell
    r[v] |= 1 << u
    return legalize(r)


def dump_case(name, a, D_str, zm, lat_wit, nets_by_delay):
    a = tuple(F(v) for v in a)
    n = len(a)
    D = F(D_str)
    H = int(D)                      # floor(D), D not integer here
    assert D.denominator != 1
    b = tuple(H + ceil_fraction(av - D) for av in a)
    chi = [1 if (D - av).denominator == 1 else 0 for av in a]
    j = int(D - zm.d_eq)
    C = zm.c_max - j
    Dj = zm.d_eq + j

    trees = gen_trees(0, n - 1)
    tree_rows = []
    for t in trees:
        dT = tree_level(t, a, 0, n - 1)
        if dT != D:
            continue
        d0 = left_depth(t)
        rowsT, cellsT = canonical_rows(t, n)
        _, out_a, lev_a = evaluate_rows(rowsT, a)
        cost_a, out_b, _ = evaluate_rows(rowsT, b)
        eT_a = max(out_a)
        K = cost_a and ceil_fraction(eT_a - D)
        tree_rows.append({
            "tree_cells": sorted(cellsT), "d_T0": d0,
            "B_T": 2 * n - 2 - d0, "D_T": str(dT),
            "E_T_a": str(eT_a), "E_T_b": str(max(out_b)),
            "K_T": ceil_fraction(eT_a - D),
            "E_T_b_minus_H": str(max(out_b) - H),
            "canonical_outputs_a": [str(o) for o in out_a],
            "canonical_outputs_b": [str(o) for o in out_b],
            "identity_Eb_HplusK": max(out_b) == H + ceil_fraction(eT_a - D),
            "identity_ox": all(
                abs(out_b[i] - (H + ceil_fraction(out_a[i] - D))) == 0
                for i in range(n)),
            "exceeding_outputs": [
                {"x": i, "level_a": str(out_a[i]),
                 "critical_paths": [[list(c) for c in p]
                                    for p in crit_paths(rowsT, lev_a, a)[i]]}
                for i in range(n) if out_a[i] > D
            ],
            "rows_hex": [hex(r) for r in rowsT],
        })

    q = min(t["B_T"] + t["K_T"] for t in tree_rows)
    qmins = [t for t in tree_rows if t["B_T"] + t["K_T"] == q]

    # augmentation witness per q-minimizer: min-cost network at delay D
    # containing the canonical base M_T
    by_delay = nets_by_delay
    s_eq = min(c for _, c, _ in by_delay[D])
    rowsT_cache = {}
    for t in qmins:
        rowsT = [int(v, 16) for v in t["rows_hex"]]
        rowsT_cache[id(t)] = rowsT
        mT = frozenset((y, x) for x, r in enumerate(rowsT)
                       for y in range(x + 1) if (r >> y) & 1)
        best = None
        for rows, c, out in by_delay[D]:
            cells = frozenset((y, x) for x, r in enumerate(rows)
                              for y in range(x + 1) if (r >> y) & 1)
            if mT <= cells and (best is None or c < best[1]):
                best = (rows, c, out)
        if best is not None:
            rows_w, c_w, out_w = best
            cells_w = frozenset((y, x) for x, r in enumerate(rows_w)
                                for y in range(x + 1) if (r >> y) & 1)
            X = sorted(cells_w - mT)
            t["gamma"] = c_w - t["B_T"]
            t["optimal_net_contains_base"] = c_w == s_eq
            trace = []
            cur = list(rowsT)
            for cell in X:
                cur = legalize_step(cur, cell)
                _, out, _ = evaluate_rows(cur, a)
                trace.append({"added": list(cell),
                              "outputs_a": [str(o) for o in out]})
            t["X_cells"] = [list(c) for c in X]
            t["witness_rows_hex"] = [hex(r) for r in rows_w]
            t["witness_outputs_a"] = [str(o) for o in out_w]
            t["augmentation_trace"] = trace

    opt = [{"rows_hex": [hex(r) for r in rows],
            "outputs_a": [str(o) for o in out],
            "last_critical": out[n - 1] == D}
           for rows, c, out in by_delay[D] if c == s_eq]

    lats = {}
    for pt in lat_wit:
        if pt.D in (Dj, Dj + 1):
            _, out, _ = evaluate_rows(list(pt.witness),
                                      tuple(F(v) for v in a))
            _, outb, _ = evaluate_rows(list(pt.witness), b)
            lats[str(pt.D)] = {
                "rows_hex": [hex(r) for r in pt.witness],
                "size": pt.size,
                "outputs_a": [str(o) for o in out],
                "outputs_b": [str(o) for o in outb],
                "identity_ox": all(
                    outb[i] == H + ceil_fraction(out[i] - D)
                    for i in range(n)),
            }
    return {
        "profile": name, "a": [str(v) for v in a], "D": str(D),
        "j": j, "x": str(D - Dj), "C": C, "H": H,
        "b": [int(v) for v in b], "chi": chi,
        "d_eq": str(zm.d_eq), "c_max": zm.c_max,
        "s_eq": s_eq, "q": q, "r": s_eq - C,
        "lattice_witnesses": lats,
        "q_minimizers": qmins,
        "optimal_networks": opt,
    }


def main():
    rng = random.Random(20261205)
    out = {}
    for n in (8, 7, 6):
        for seed in range(6):
            for fam, a in profiles_for(n, rng):
                name = f"n{n}_{fam}_s{seed}"
                targets = {d for (nm, d) in CASES if nm == name}
                if not targets:
                    continue
                a = tuple(F(v) for v in a)
                zm = classify(a)
                lat = equality_front(a)
                nets_by_delay = {}
                for rows in all_networks(n):
                    cost, outputs, _ = evaluate_rows(list(rows), a)
                    nets_by_delay.setdefault(max(outputs), []).append(
                        (rows, cost, outputs))
                for d in targets:
                    out[f"{name} D={d}"] = dump_case(
                        name, a, d, zm, lat, nets_by_delay)
                    print(f"dumped {name} D={d}", flush=True)
    (OUT / "five_cases_dump.json").write_text(json.dumps(out, indent=1))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
