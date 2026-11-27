"""Tree-level audit of the real-tail formula over ALL ordered full binary
trees (review 2026-11-27, corrected setting).

The hypothesis space of eq:real-tail-tree is the family of ALL ordered
full binary trees with N ordered leaves (count = Catalan(N-1)), not only
CellMap-realizable ones; the canonical network M_T is defined for every
such tree.  A valid CellMap is determined by its last-output tree, so
the realizable trees are a subfamily -- but the maximizer in
    s_=(D) = 2N - 2 - max_{T: D_T(a)=D} d_T(0),   D > D_ripple(a)
ranges over the whole family.

Per tree T (leaves 0..N-1, root at depth 0):
  d_T(v)   -- number of internal nodes (cells) on the path root -> v;
  D_T(a)   -- max_v (a_v + d_T(v));
  d_T(0)   -- leftmost leaf depth.
Internal vertex u has leaf interval I(u) = [lo(u), hi(u)]; it is
ADDITIONAL if lo(u) > 0.  T has a COMMON CRITICAL STEM if some critical
leaf b (a_b + d_T(b) = D_T) lies in EVERY additional vertex:
    forall u: lo(u) > 0  ==>  b in [lo(u), hi(u)].
Predicates per achievable D > D_ripple(a):
  E_trunk: some d_T(0)-maximizer among {T: D_T = D} has a common stem;
  the maximizer value itself is compared against the exact s_=(D)
  (computed separately by CellMap brute force / the certified oracle).

Sanity case from the colleague's note: a = (5,0,0), N = 3, D = 6
(< D_ripple = 7, i.e. OUTSIDE the strict tail): the unique maximizer is
(0,(1,2)) with d_T(0) = 1, the only additional vertex is [1,2], the
unique critical leaf is 0, and 0 not in [1,2] -- E_trunk false.  The
cascade (2,2,1) has D_T = 7 and does not enter D = 6.

Exact rational arithmetic throughout.  Numerical evidence, not proof.

    ulimit -v 8388608 && .venv/bin/python \
        experiments/tail_audit/brute_tail_trees.py
"""
from __future__ import annotations

import argparse
import json
import time
from fractions import Fraction
from pathlib import Path

from fronts.tail_exact.tail_dp import max_d0_for_delay, ripple_delay

HERE = Path(__file__).parent
OUT = HERE / "out"


def gen_trees(u, v):
    """all ordered full binary trees with ordered leaves u..v; a tree is
    ('leaf', u) or ('node', k, left, right) whose root splits [u,v] into
    [u,k-1] and [k,v]"""
    if u == v:
        yield ("leaf", u)
        return
    for k in range(u + 1, v + 1):
        for left in gen_trees(u, k - 1):
            for right in gen_trees(k, v):
                yield ("node", k, left, right)


def analyze(tree, u, v, depth, depths, extras):
    """collect leaf depths and additional-vertex intervals"""
    if tree[0] == "leaf":
        depths[u] = depth
        return
    _, k, left, right = tree
    if u > 0:
        extras.append((u, v))
    analyze(left, u, k - 1, depth + 1, depths, extras)
    analyze(right, k, v, depth + 1, depths, extras)


def tree_facts(tree, n):
    depths = [0] * n
    extras = []
    analyze(tree, 0, n - 1, 0, depths, extras)
    return depths, extras


def root_right_level(tree, a):
    """D_R: level of the right subtree root = max over its leaves of
    (a_v + depth within the right subtree); requires the root split"""
    if tree[0] == "leaf":
        return None, None
    _, k, left, right = tree
    if right[0] == "leaf":
        return k, Fraction(a[k])
    depths = {}
    extras = []
    analyze(right, k, len(a) - 1, 0, depths, extras)
    d_r = max(a[v] + depths[v] for v in depths)
    return k, d_r


def has_stem(crit, extras):
    return any(all(lo <= b <= hi for lo, hi in extras) for b in crit)


def scan_profile(a, trees, n, strict_only=True):
    a = tuple(Fraction(x) for x in a)
    drip = ripple_delay(a)
    groups = {}                    # D_T -> list of (d0, stem, k, d_r, tree_id)
    for tid, (tree, depths, extras) in enumerate(trees):
        d_t = max(a[v] + depths[v] for v in range(n))
        crit = [v for v in range(n) if a[v] + depths[v] == d_t]
        stem = has_stem(crit, extras)
        k, d_r = root_right_level(tree, a)
        rec = (depths[0], stem, k, d_r, tid)
        groups.setdefault(d_t, []).append(rec)

    rows_out, certs = [], []
    for d_t in sorted(groups):
        if strict_only and d_t <= drip:
            continue
        recs = groups[d_t]
        m = max(r[0] for r in recs)
        argmax = [r for r in recs if r[0] == m]
        e_trunk = any(r[1] for r in argmax)
        # targeted class p.4: critical leaf in R and
        # D_R = D - 1 < D_ripple(a[k:])
        targeted = []
        for r in argmax:
            _, _, k, d_r, tid = r
            if k is None or d_r is None or d_r != d_t - 1:
                continue
            if d_r < ripple_delay(a[k:]):
                targeted.append({"k": k, "D_R": str(d_r),
                                 "d_ripple_suffix": str(ripple_delay(a[k:])),
                                 "tree_id": tid, "stem": r[1]})
        dp = max_d0_for_delay(a, d_t)
        row = {"D": str(d_t), "max_d0": m, "n_argmax": len(argmax),
               "E_trunk": e_trunk, "dp_d0": dp,
               "targeted_argmax": targeted}
        if dp is not None and dp != m:
            row["dp_mismatch"] = True
            certs.append({"profile": [str(x) for x in a], "D": str(d_t),
                          "broad_max_d0": m, "dp_d0": dp,
                          "argmax_tree_ids": [r[4] for r in argmax]})
        if not e_trunk:
            row["E_trunk_false"] = True
            certs.append({"profile": [str(x) for x in a], "D": str(d_t),
                          "kind": "E_trunk_false", "max_d0": m,
                          "argmax_tree_ids": [r[4] for r in argmax],
                          "any_stem_in_group": any(r[1] for r in recs)})
        rows_out.append(row)
    return {"profile": [str(x) for x in a], "d_ripple": str(drip),
            "n": n, "table": rows_out}, certs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", default="3,4,5,6")
    ap.add_argument("--samples", type=int, default=400)
    ap.add_argument("--values", default="quarters")
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--tag", default="trees")
    args = ap.parse_args()
    vals = {"halves": [Fraction(0), Fraction(1, 2), Fraction(1),
                       Fraction(3, 2)],
            "quarters": [Fraction(0), Fraction(1, 4), Fraction(1, 2),
                         Fraction(3, 4), Fraction(1)]}[args.values]

    # sanity: the colleague's counterexample
    trees3 = [(t, *tree_facts(t, 3)) for t in gen_trees(0, 2)]
    tbl, _ = scan_profile((5, 0, 0), trees3, 3, strict_only=False)
    d6 = [r for r in tbl["table"] if r["D"] == "6"]
    assert d6 and d6[0]["max_d0"] == 1 and d6[0]["E_trunk"] is False, \
        f"sanity failed: {d6}"
    print("sanity a=(5,0,0) D=6: max_d0=1, E_trunk=false  OK", flush=True)

    import random
    all_certs, stats = [], []
    for n in [int(x) for x in args.n.split(",")]:
        t0 = time.monotonic()
        trees = [(t, *tree_facts(t, n)) for t in gen_trees(0, n - 1)]
        rng = random.Random(args.seed + n)
        from itertools import product
        if n <= 7:
            profiles = product(vals, repeat=n)
            mode = "exhaustive"
        else:
            seen = set()
            profiles = []
            while len(profiles) < args.samples:
                p = tuple(rng.choice(vals) for _ in range(n))
                if p not in seen:
                    seen.add(p)
                    profiles.append(p)
            profiles = iter(profiles)
            mode = "sample"
        n_prof = n_bad = n_trunk_false = 0
        for a in profiles:
            table, certs = scan_profile(a, trees, n)
            n_prof += 1
            n_bad += len(certs)
            n_trunk_false += sum(1 for r in table["table"]
                                 if r.get("E_trunk_false"))
            for c in certs:
                c["mode"] = mode
            all_certs.extend(certs)
            for c in certs:
                print("CERT", json.dumps(c)[:300], flush=True)
        st = {"n": n, "mode": mode, "profiles": n_prof,
              "trees": len(trees), "certificates": n_bad,
              "E_trunk_false_rows": n_trunk_false,
              "sec": round(time.monotonic() - t0, 1)}
        stats.append(st)
        print(json.dumps(st), flush=True)
    (OUT / f"tree_certificates_{args.tag}.json").write_text(
        json.dumps(all_certs, indent=1))
    (OUT / f"tree_stats_{args.tag}.json").write_text(json.dumps(stats, indent=1))
    print("certificates:", len(all_certs))


if __name__ == "__main__":
    main()
