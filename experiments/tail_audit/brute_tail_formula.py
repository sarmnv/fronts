"""Brute-force audit of the real-tail formula (review 2026-11-27).

Formula under audit (draft, eq:real-tail-tree), strict tail D > D_ripple:

    s_=(D) = 2N - 2 - max { d_T(0) : T tree on [0, N-1], D_T = D },

with the draft's requirement that the maximizing tree's CANONICAL NETWORK
have full delay exactly D (not only the last output).  A valid CellMap is
uniquely determined by its last-output tree (every active cell is forced
downward by the companion condition), so enumerating all CellMaps of
width N enumerates exactly the candidate trees.

For each profile the scan computes, over ALL networks:
  - cost, per-output levels, D_full = max_x L(x,0), D_T = L(N-1,0);
  - d_T(0) = length of the leftmost cell chain (iterate the lowest cell
    above bit 0: x <- z-1, z = lowest set bit of rows[x] above 0);
  - root split k (lowest source > 0 in row N-1) and D_R = L(N-1,k)
    (level of the right subtree root), for the targeted class
    D_R = D - 1 < D_ripple(a[k:]).

Checks per achievable D > D_ripple:
  exact(D)     = min cost over networks with D_full = D      (brute force)
  dp(D)        = tail_dp.max_d0_for_delay(a, D)              (the DP)
  F_A(D)       = 2N-2 - max d_T(0) over {D_T = D}            (literal formula)
  F_B(D)       = 2N-2 - max d_T(0) over {D_T = D, D_full = D}
                 (formula with the draft's full-delay requirement)
Mismatches exact != 2N-2-dp, exact != F_A, exact != F_B, dp != brute max
are reported with full certificates (rows, levels, costs).  F_A != F_B is
the "formula holds but the common-critical-stem maximizer is absent"
case: the maximizing tree has no canonical realization of full delay D.

Everything is exact rational arithmetic (integer scaling internally).
This is numerical evidence, not a proof.

    ulimit -v 8388608 && .venv/bin/python experiments/tail_audit/brute_tail_formula.py
"""
from __future__ import annotations

import argparse
import json
import math
import time
from fractions import Fraction
from pathlib import Path

from fronts.cellmap.enumerator import all_networks
from fronts.cellmap.model import F
from fronts.tail_exact.tail_dp import max_d0_for_delay, ripple_delay

HERE = Path(__file__).parent
OUT = HERE / "out"
INF = 10 ** 9


def scale_of(a):
    scale = 1
    for x in a:
        scale = scale * x.denominator // math.gcd(scale, x.denominator)
    return scale


def levels_full(rows, a_int, unit):
    """per-row level lists L(x, y) over the row's active sources (ints)"""
    n = len(a_int)
    levels = [None] * n
    for x in range(n):
        row = rows[x]
        lv = [None] * (x + 1)
        lv[x] = a_int[x]
        prev = x
        prev_lv = a_int[x]
        for y in range(x - 1, -1, -1):
            if not (row >> y) & 1:
                continue
            other = levels[prev - 1][y]
            cur = unit + (prev_lv if prev_lv >= other else other)
            lv[y] = cur
            prev_lv = cur
            prev = y
        levels[x] = lv
    return levels


def chain_cells(rows, leaf=0):
    """cells on the path from the root to the given leaf: list of
    (x, y) = cell (y, x) covering the leaf, top to bottom"""
    n = len(rows)
    out = []
    cur = n - 1
    while cur >= 1:
        row = rows[cur]
        y = max(b for b in range(cur + 1) if (row >> b) & 1 and b <= leaf)
        out.append((cur, y))
        if y == leaf:
            break
        nxt = min(b for b in range(y + 1, cur + 1) if (row >> b) & 1)
        cur = nxt - 1
    return out


def d_Tv(rows):
    """d_T(v) for every leaf v: number of cells covering v (tree depth)"""
    n = len(rows)
    d = [0] * n
    for x in range(1, n):
        row = rows[x]
        bits = [b for b in range(x + 1) if (row >> b) & 1]
        for i, y in enumerate(bits):
            for v in range(y, bits[i + 1] if i + 1 < len(bits) else x + 1):
                if v <= x:
                    d[v] = max(d[v], len(bits) - 1 - i)
    return d


def d_T0(rows):
    """length of the leftmost cell chain: number of cells covering input 0"""
    n = len(rows)
    cur = n - 1
    d = 0
    while cur >= 1:
        mask = rows[cur] >> 1
        if not mask:
            break
        z = (mask & -mask).bit_length()          # bit position + 1
        d += 1
        cur = z - 1
    return d


def root_split(rows):
    """k = lowest source > 0 in row N-1 (root cell's right subtree);
    returns k or None for the trivial single-cell row {0, N-1}? -- k is
    always defined since the diagonal bit is set"""
    mask = rows[-1] >> 1
    if not mask:
        return None
    return (mask & -mask).bit_length()


def scan_profile(a, nets, n):
    """full scan of one profile; returns the per-D table + certificates"""
    a = tuple(F(x) for x in a)
    scale = scale_of(a)
    a_int = tuple(int(x * scale) for x in a)
    drip = ripple_delay(a)

    # groups: D_full -> (min cost, witness), D_T -> max d0
    exact = {}
    exact_wit = {}
    maxd0_dt = {}
    d0_wit = {}
    maxd0_dt_full = {}          # d0 max restricted to D_full == D_T
    d0_full_wit = {}
    # item-3 proxies, per D_T group, tracked at the RUNNING max d0:
    # stem_any: some d0-maximizer has a critical leaf ON the leaf-0 chain
    # p2_any:   some d0-maximizer has D_full == D_T AND the same leaf
    #           attains the tree and the network maxima
    stem_any, p2_any = {}, {}
    # targeted class p.4: (D, k, D_R, d0) rows with D_R = D-1 < drip(suffix)
    targeted = []

    for rows, cost in nets:
        lv = levels_full(rows, a_int, scale)
        outs = [lv[x][0] for x in range(n)]
        d_full = max(outs)
        d_t = outs[-1]
        d0 = d_T0(rows)

        key_full = Fraction(d_full, scale)
        if key_full not in exact or cost < exact[key_full]:
            exact[key_full] = cost
            exact_wit[key_full] = rows
        key_t = Fraction(d_t, scale)
        if STEM_CHECK and d0 >= maxd0_dt.get(key_t, -1):
            # exact predicates of the colleague's note, evaluated lazily
            # only for potential d0-maximizers (new max or tie)
            if d0 > maxd0_dt.get(key_t, -1):
                stem_any[key_t] = False
                p2_any[key_t] = False
            dvals = d_Tv(rows)
            crit = [v for v in range(n)
                    if a_int[v] + dvals[v] * scale == d_t]
            # trunk: some critical leaf b belongs to EVERY cell interval
            # [y, z-1] with y > 0 (additional vertices are exactly the
            # cells with lo(u) = y > 0)
            extra = []
            for x in range(1, n):
                bits = [b for b in range(x + 1) if (rows[x] >> b) & 1]
                for i, y in enumerate(bits[:-1]):
                    if y > 0:
                        extra.append((y, bits[i + 1]))      # covers [y, z)
            if any(all(y <= b < z for y, z in extra) for b in crit):
                stem_any[key_t] = True
            if d_full == d_t and any(outs[v] == d_full for v in crit):
                p2_any[key_t] = True
        if d0 > maxd0_dt.get(key_t, -1):
            maxd0_dt[key_t] = d0
            d0_wit[key_t] = (rows, d_full)
        if d_full == d_t:
            if d0 > maxd0_dt_full.get(key_t, -1):
                maxd0_dt_full[key_t] = d0
                d0_full_wit[key_t] = rows
        if d_t > drip:
            k = root_split(rows)
            if k is not None:
                d_r = Fraction(lv[-1][k], scale)
                if d_r == key_t - 1:
                    suf = a[k:]
                    if d_r < ripple_delay(suf):
                        targeted.append({"D": str(key_t), "k": k,
                                         "D_R": str(d_r),
                                         "d_ripple_suffix": str(
                                             ripple_delay(suf)),
                                         "d0": d0, "rows": rows})

    # per-D checks
    rows_out = []
    certs = []
    for D in sorted(exact):
        if D <= drip:
            continue
        e = exact[D]
        dp = max_d0_for_delay(a, D)
        m_dt = maxd0_dt.get(D)
        m_full = maxd0_dt_full.get(D)
        f_a = None if m_dt is None else 2 * (n - 1) - m_dt
        f_b = None if m_full is None else 2 * (n - 1) - m_full
        row = {"D": str(D), "exact": e, "dp_d0": dp,
               "brute_max_d0_DT": m_dt, "brute_max_d0_DT_full": m_full,
               "F_A": f_a, "F_B": f_b}
        bad = []
        if STEM_CHECK:
            row["E_trunk"] = stem_any.get(D)
            row["E_canon"] = (f_a == f_b) if (f_a is not None
                              and f_b is not None) else None
            if stem_any.get(D) is False:
                bad.append("E_trunk_false")
                row["mismatch"] = bad
        if dp is not None and e != 2 * (n - 1) - dp:
            bad.append("exact!=2N-2-dp")
        if f_a is not None and e != f_a:
            bad.append("exact!=F_A")
        if f_b is not None and e != f_b:
            bad.append("exact!=F_B")
        if dp is not None and m_dt is not None and dp != m_dt:
            bad.append("dp!=brute_DT")
        if f_a is not None and f_b is not None and f_a != f_b:
            bad.append("F_A!=F_B(stem-absent)")
        if bad:
            row["mismatch"] = bad
            w_rows, w_full = d0_wit[D]
            lv_e = levels_full(exact_wit[D], a_int, scale)
            lv_w = levels_full(w_rows, a_int, scale)
            certs.append({
                "profile": [str(x) for x in a], "D": str(D), "exact": e,
                "exact_witness": {"rows": exact_wit[D],
                                  "cost": e,
                                  "outputs": [str(Fraction(lv_e[x][0], scale))
                                              for x in range(n)]},
                "max_d0_tree_witness": {"rows": w_rows, "d0": m_dt,
                                        "D_T": str(D),
                                        "D_full": str(Fraction(w_full, scale)),
                                        "outputs": [
                                            str(Fraction(lv_w[x][0], scale))
                                            for x in range(n)]},
                "dp_d0": dp})
        rows_out.append(row)
    return {"profile": [str(x) for x in a], "d_ripple": str(drip),
            "n": n, "table": rows_out, "targeted_DR": targeted,
            "n_targeted": len(targeted)}, certs


def gen_profiles(n, mode, seed):
    vals = (VALUES if mode == "exhaustive"
            else [Fraction(0), Fraction(1, 4), Fraction(1, 2),
                  Fraction(3, 4), Fraction(1)])
    if mode == "exhaustive":
        from itertools import product
        yield from product(vals, repeat=n)
    else:
        import random
        rng = random.Random(seed + n)
        seen = set()
        while len(seen) < SAMPLES:
            p = tuple(rng.choice(vals) for _ in range(n))
            if p not in seen:
                seen.add(p)
                yield p


VALUES = [Fraction(0), Fraction(1, 2), Fraction(1), Fraction(3, 2)]


SAMPLES = 0     # set in main
STEM_CHECK = False


def main():
    global SAMPLES, VALUES, STEM_CHECK
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", default="4,5,6")
    ap.add_argument("--mode", default="mixed",
                    choices=["mixed", "exhaustive", "sample"])
    ap.add_argument("--samples", type=int, default=60)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--values", default="halves",
                    choices=["halves", "quarters"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--stem-check", action="store_true")
    args = ap.parse_args()
    STEM_CHECK = args.stem_check
    if args.values == "quarters":
        VALUES = [Fraction(0), Fraction(1, 4), Fraction(1, 2),
                  Fraction(3, 4), Fraction(1)]
    SAMPLES = args.samples
    OUT.mkdir(exist_ok=True)

    all_certs = []
    stats = []
    for n in [int(x) for x in args.n.split(",")]:
        t0 = time.monotonic()
        nets = [(r, sum(x.bit_count() - 1 for x in r))
                for r in all_networks(n)]
        if args.mode == "exhaustive" or (args.mode == "mixed" and n <= 5):
            mode = "exhaustive"
        else:
            mode = "sample"
        n_profiles = 0
        n_mismatch = 0
        n_targeted = 0
        for a in gen_profiles(n, mode, args.seed):
            table, certs = scan_profile(a, nets, n)
            n_profiles += 1
            n_mismatch += len(certs)
            n_targeted += table["n_targeted"]
            for c in certs:
                c["mode"] = mode
            all_certs.extend(certs)
            if certs:
                for c in certs:
                    print("MISMATCH", json.dumps(c)[:400], flush=True)
        dt = time.monotonic() - t0
        st = {"n": n, "mode": mode, "profiles": n_profiles,
              "networks_per_profile": len(nets), "mismatches": n_mismatch,
              "targeted_DR_rows": n_targeted, "sec": round(dt, 1)}
        stats.append(st)
        print(json.dumps(st), flush=True)
    tag = f"_{args.tag}" if args.tag else ""
    (OUT / f"certificates{tag}.json").write_text(
        json.dumps(all_certs, indent=1))
    (OUT / f"stats{tag}.json").write_text(json.dumps(stats, indent=1))
    print("certificates:", len(all_certs), "->",
          OUT / f"certificates{tag}.json")


if __name__ == "__main__":
    main()
