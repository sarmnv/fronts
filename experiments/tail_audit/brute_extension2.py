"""Tree-extension lemma over ALL ordered full binary trees (v2).

Statement (literal): for every tree U on inputs 0..n-1 with
    D_U(a_0..a_{n-1}) = D > D_ripple(a_0..a_n)
there is a tree V on 0..n with D_V(a) = D and d_V(0) >= d_U(0) + 1.

Both sides range over the FULL ordered-binary-tree family (the
hypothesis space of the tail formula), not only CellMap-realizable
trees.  Value grid includes spread profiles (single late spikes), which
the v1 quarter-grid missed -- for a=(0,0,0,5,0), U=(0,(1,(2,3))) the
premise holds (D_U=8 > D_ripple=7) and V=((0,1),((2,3),4)) witnesses
the extension; this sanity case is asserted below.

    ulimit -v 8388608 && .venv/bin/python \
        experiments/tail_audit/brute_extension2.py
"""
from __future__ import annotations

import json
import time
from fractions import Fraction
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


def facts(tree, n):
    d = [0] * n
    depths_of(tree, 0, n - 1, 0, d)
    return d


def check(a, trees_u, trees_v, n, threshold):
    """returns list of failing U certificates"""
    a = tuple(Fraction(x) for x in a)
    drip = ripple_delay(a[:n + 1] if threshold == "extended" else a[:n])
    best_v = {}
    for d in trees_v:
        dv = max(a[v] + d[v] for v in range(n + 1))
        if d[0] > best_v.get(dv, -1):
            best_v[dv] = d[0]
    fails = []
    for d in trees_u:
        du = max(a[v] + d[v] for v in range(n))
        if du <= drip:
            continue
        if best_v.get(du, -1) < d[0] + 1:
            fails.append({"D_U": str(du), "d0_U": d[0],
                          "best_d0_V_at_D": best_v.get(du),
                          "d_U": [str(x) for x in d]})
    return fails, drip


def main():
    import random
    rng = random.Random(7)
    # sanity: the colleague's case
    a = (Fraction(0), Fraction(0), Fraction(0), Fraction(5), Fraction(0))
    tu = [facts(t, 4) for t in gen_trees(0, 3)]
    tv = [facts(t, 5) for t in gen_trees(0, 4)]
    fails, drip = check(a, tu, tv, 4, "extended")
    assert str(drip) == "7", drip
    assert not fails, fails
    du = [d for d in tu if d == [1, 2, 3, 3]]
    assert du, "colleague's U not found in tree family"
    print("sanity a=(0,0,0,5,0): premise holds (Drip=7), extension "
          "witnessed  OK", flush=True)

    vals = [Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(1),
            Fraction(2), Fraction(5)]
    spikes = [Fraction(1), Fraction(2), Fraction(3), Fraction(5)]
    all_certs, stats = [], []
    for n in (4, 5, 6, 7, 8):
        t0 = time.monotonic()
        tu = [facts(t, n) for t in gen_trees(0, n - 1)]
        tv = [facts(t, n + 1) for t in gen_trees(0, n)]
        profiles = []
        seen = set()
        for _ in range(300):                     # random mixed
            p = tuple(rng.choice(vals) for _ in range(n + 1))
            if p not in seen:
                seen.add(p)
                profiles.append(p)
        for pos in range(n + 1):                # single-spike family
            for s in spikes:
                p = [Fraction(0)] * (n + 1)
                p[pos] = s
                p = tuple(p)
                if p not in seen:
                    seen.add(p)
                    profiles.append(p)
        for threshold in ("extended", "own"):
            n_checked = n_fail = 0
            for a in profiles:
                fails, _ = check(a, tu, tv, n, threshold)
                n_checked += sum(
                    1 for d in tu
                    if max(a[v] + d[v] for v in range(n)) > (
                        ripple_delay(a) if threshold == "extended"
                        else ripple_delay(a[:n])))
                n_fail += len(fails)
                for f in fails:
                    f.update({"n": n, "threshold": threshold,
                              "profile": [str(x) for x in a]})
                    all_certs.append(f)
                    print("CERT", json.dumps(f)[:260], flush=True)
            st = {"n": n, "threshold": threshold,
                  "profiles": len(profiles), "U_checked": n_checked,
                  "failures": n_fail, "sec": round(time.monotonic() - t0, 1)}
            stats.append(st)
            print(json.dumps(st), flush=True)
    (OUT / "extension2_certificates.json").write_text(
        json.dumps(all_certs, indent=1))
    (OUT / "extension2_stats.json").write_text(json.dumps(stats, indent=1))
    print("done, certificates:", len(all_certs))


if __name__ == "__main__":
    main()
