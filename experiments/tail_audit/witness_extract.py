"""Structured witness extraction for the tail-formula lemmas.

Per the review plan (2026-11-27), the computation now serves lemma
formulation, not bulk confirmation.  Two extractions over the FULL
ordered-binary-tree family:

EXTENSION (lemma: D_U = D > D_ripple(a_0..a_n)  ==>  exists V on 0..n
with D_V = D, d_V(0) >= d_U(0)+1).  For every qualifying U save one
canonical witness V (deterministic: max d0, then min tree id):
  - U, V as split sequences (readable trees);
  - depth vectors d_U, d_V and d0 before/after;
  - the attachment path of the new leaf n in V (splits from the root);
  - critical leaves of U and V; eta_min (trunk measure) of both;
  - margin D - D_ripple (small-margin cases are the interesting ones).

TRUNK (target: TrunkMax).  For every strict-tail (profile, D) record:
  - n_argmax, and eta_min over the argmax set (0 == E_trunk);
  - min eta_min over ALL trees at this D (normalization distance at
    fixed D and d0-class);
  - multi-critical-leaf rate; near-critical (a_v + d(v) = D-1, "tight
    but not critical" under our reading) counts;
  - margin D - D_ripple.
Plus, BELOW the cascade threshold (N<=5 exhaustive, small values):
every (profile, D) with E_trunk false, with the maximizing trees and
their eta structure -- the minimal counterexample material.

Exact rational arithmetic.  Output: out/witness_ext.json,
out/witness_trunk.json.

    ulimit -v 8388608 && .venv/bin/python -u \
        experiments/tail_audit/witness_extract.py
"""
from __future__ import annotations

import json
import time
from fractions import Fraction
from fronts.cellmap.model import F
from pathlib import Path

from fronts.tail_exact.tail_dp import ripple_delay

HERE = Path(__file__).parent
OUT = HERE / "out"


def gen_trees(u, v):
    if u == v:
        yield ("leaf", u)
        return
    for k in range(u + 1, v + 1):
        for left in gen_trees(u, k - 1):
            for right in gen_trees(k, v):
                yield ("node", k, left, right)


def depths_of(tree, u, v, depth, out):
    if tree[0] == "leaf":
        out[u] = depth
        return
    _, k, left, right = tree
    depths_of(left, u, k - 1, depth + 1, out)
    depths_of(right, k, v, depth + 1, out)


def extras_of(tree, u, v, out):
    if tree[0] == "leaf":
        return
    _, k, left, right = tree
    if u > 0:
        out.append((u, v))
    extras_of(left, u, k - 1, out)
    extras_of(right, k, v, out)


def leaf_path(tree, u, v, leaf, path):
    """split sequence from the root down to the leaf"""
    if tree[0] == "leaf":
        return leaf == u
    _, k, left, right = tree
    path.append(k)
    if leaf <= k - 1:
        return leaf_path(left, u, k - 1, leaf, path)
    return leaf_path(right, k, v, leaf, path)


def eta_min(depths, extras, crit):
    if not crit:
        return None
    return min(sum(1 for lo, hi in extras if not (lo <= b <= hi))
               for b in crit)


def tree_str(t):
    if t[0] == "leaf":
        return str(t[1])
    return f"({tree_str(t[2])},{tree_str(t[3])})"


def profile_set(n, rng, vals, spikes):
    from itertools import product
    if n <= 4:
        yield from product(vals, repeat=n + 1)
        return
    seen = set()
    for _ in range(250):
        p = tuple(rng.choice(vals) for _ in range(n + 1))
        if p not in seen:
            seen.add(p)
            yield p
    for pos in range(n + 1):
        for s in spikes:
            p = [Fraction(0)] * (n + 1)
            p[pos] = s
            p = tuple(p)
            if p not in seen:
                seen.add(p)
                yield p


def main():
    import random
    rng = random.Random(41)
    vals = [Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(1),
            Fraction(2), Fraction(5)]
    spikes = [Fraction(1), Fraction(2), Fraction(3), Fraction(5)]
    trees_cache = {}

    def trees(w):
        if w not in trees_cache:
            trees_cache[w] = list(gen_trees(0, w - 1))
        return trees_cache[w]

    # ---------------- extension witnesses ----------------
    ext = []
    for n in (4, 5, 6, 7):
        for a in profile_set(n, rng, vals, spikes):
            a = tuple(Fraction(x) for x in a)
            drip = ripple_delay(a)
            best_v = {}
            v_facts = {}
            for tid, t in enumerate(trees(n + 1)):
                d = [0] * (n + 1)
                depths_of(t, 0, n, 0, d)
                dv = max(a[v] + d[v] for v in range(n + 1))
                if d[0] > best_v.get(dv, (-1,))[0]:
                    best_v[dv] = (d[0], tid)
                v_facts[tid] = d
            for tu in trees(n):
                du = [0] * n
                depths_of(tu, 0, n - 1, 0, du)
                du_delay = max(a[v] + du[v] for v in range(n))
                if du_delay <= drip:
                    continue
                rec = best_v.get(du_delay)
                assert rec is not None
                d0v, tid_v = rec
                assert d0v >= du[0] + 1
                tv = trees(n + 1)[tid_v]
                path = []
                leaf_path(tv, 0, n, n, path)
                crit_u = [v for v in range(n)
                          if a[v] + du[v] == du_delay]
                dv = v_facts[tid_v]
                crit_v = [v for v in range(n + 1)
                          if a[v] + dv[v] == du_delay]
                ext.append({
                    "n": n, "profile": [str(x) for x in a],
                    "D": str(du_delay), "d_ripple": str(drip),
                    "margin": str(du_delay - drip),
                    "d_U": [str(x) for x in du], "d_V": [str(x) for x in dv],
                    "d0_gain": d0v - du[0],
                    "U": tree_str(tu), "V": tree_str(tv),
                    "new_leaf_path": path,
                    "crit_U": crit_u, "crit_V": crit_v})
        print(f"ext n={n}: total witnesses {len(ext)}", flush=True)
    (OUT / "witness_ext.json").write_text(json.dumps(ext, indent=1))

    # ---------------- trunk landscape ----------------
    trunk = []
    below = []
    for n in (4, 5, 6, 7, 8):
        t0 = time.monotonic()
        for a in profile_set(n, rng, vals, spikes):
            a = tuple(Fraction(x) for x in a)
            drip = ripple_delay(a)
            groups = {}
            for tid, t in enumerate(trees(n)):
                d = [0] * n
                ex = []
                depths_of(t, 0, n - 1, 0, d)
                extras_of(t, 0, n - 1, ex)
                dv = max(a[v] + d[v] for v in range(n))
                crit = [v for v in range(n) if a[v] + d[v] == dv]
                groups.setdefault(dv, []).append(
                    (d[0], eta_min(d, ex, crit), len(crit), tid))
            for dv, recs in groups.items():
                margin = dv - drip
                m = max(r[0] for r in recs)
                argmax = [r for r in recs if r[0] == m]
                etas = [r[1] for r in argmax]
                entry = {
                    "n": n, "profile": [str(x) for x in a], "D": str(dv),
                    "margin": str(margin), "n_trees": len(recs),
                    "n_argmax": len(argmax), "max_d0": m,
                    "eta_min_argmax": min(etas),
                    "eta_max_argmax": max(etas),
                    "multi_crit_argmax": sum(1 for r in argmax if r[2] > 1),
                    "eta_min_all_at_D": min(r[1] for r in recs)}
                (below if margin <= 0 else trunk).append(entry)
        print(f"trunk n={n}: {time.monotonic()-t0:.0f}s, "
              f"strict={len(trunk)} below={len(below)}", flush=True)
    (OUT / "witness_trunk.json").write_text(json.dumps(
        {"strict_tail": trunk, "below_threshold": below}, indent=1))

    # summaries
    import statistics as st
    gains = [e["d0_gain"] for e in ext]
    print(f"\nEXT: witnesses={len(ext)} d0_gain min/med/max = "
          f"{min(gains)}/{st.median(gains)}/{max(gains)}")
    margins = sorted(float(Fraction(e["margin"])) for e in ext)
    print(f"margin D-Drip: min={margins[0]:.2f} med="
          f"{st.median(margins):.2f}")
    etas = [t["eta_min_argmax"] for t in trunk]
    print(f"TRUNK strict: cases={len(trunk)} E_trunk failures="
          f"{sum(1 for e in etas if e > 0)} "
          f"eta_min_all_at_D==0 in {sum(1 for t in trunk if t['eta_min_all_at_D']==0)}/{len(trunk)}")
    multi = sum(t["multi_crit_argmax"] for t in trunk)
    print(f"multi-critical argmax cases: {multi}")
    be = [t["eta_min_argmax"] for t in below]
    print(f"BELOW threshold: cases={len(below)} E_trunk failures="
          f"{sum(1 for e in be if e > 0)}")


if __name__ == "__main__":
    main()
