"""Verifying the sharpened hypotheses (review round 2026-11-27, evening).

Over the FULL ordered-binary-tree families (Catalan enumeration -- our
tree scans are already exhaustive, so "the full set of old trees" is by
construction):

H_plus2   m(a_{<=n}, D) >= m(a_{<n}, D) + 2           (global extension +2)
H_lower   m(a_{<n}, D-1) >= m(a_{<n}, D) + 1          (delay lowering)
          (checked where D-1 is achievable by old trees)

Checks:
  A. on the 1294 unique (profile, D) extension combos from
     witness_ext.json: H_plus2, H_lower, and in root-insertion cases
     (new leaf at the root, path length 1) d_W(0) == m(a_{<n}, D-1);
  B. in the 19 non-root combos: does a ROOT witness exist -- a tree W on
     old inputs with D_W = D-1 and d_W(0) >= d_U(0) (+1 gain) resp.
     >= d_U(0)+1 (+2 gain), for EVERY stored U of the combo;
  C. domain map: for a fresh profile batch, at EVERY achievable D (both
     widths), where do H_plus2 / H_lower hold and where do they fail --
     expecting the failures to concentrate at/below D_ripple.

Exact rational arithmetic.  Output: out/hypotheses_check.json + summary.

    ulimit -v 8388608 && .venv/bin/python -u \
        experiments/tail_audit/verify_hypotheses.py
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


def max_d0_by_delay(a, w, cache):
    """full tree family width w: delay -> max d0 (None-safe dict)"""
    key = (tuple(a), w)
    if key in cache:
        return cache[key]
    res = {}
    for t in gen_trees(0, w - 1):
        d = [0] * w
        depths_of(t, 0, w - 1, 0, d)
        dv = max(a[v] + d[v] for v in range(w))
        if d[0] > res.get(dv, -1):
            res[dv] = d[0]
    cache[key] = res
    return res


def main():
    ext = json.loads((OUT / "witness_ext.json").read_text())
    combos = {}
    for e in ext:
        key = (e["n"], tuple(e["profile"]), Fraction(e["D"]))
        combos.setdefault(key, []).append(e)
    print(f"unique (profile, D) combos: {len(combos)}")

    cache = {}
    report = {"plus2_fail": [], "lower_fail": [], "root_dW_eq_m": 0,
              "root_dW_ne_m": [], "nonroot": [], "n_root": 0,
              "n_nonroot": 0}
    for (n, prof, D), recs in sorted(combos.items(), key=str):
        a = tuple(Fraction(x) for x in prof)
        a_old = a[:n]
        m_new = max_d0_by_delay(a, n + 1, cache)
        m_old = max_d0_by_delay(a_old, n, cache)
        mn = m_new.get(D)
        mo = m_old.get(D)
        if mn is None or mo is None:
            continue
        if mn < mo + 2:
            report["plus2_fail"].append({"profile": prof, "D": str(D),
                                         "m_new": mn, "m_old": mo})
        mo1 = m_old.get(D - 1)
        if mo1 is not None and mo1 < mo + 1:
            report["lower_fail"].append({"profile": prof, "D": str(D),
                                         "m_old_Dm1": mo1, "m_old": mo})
        roots = [e for e in recs if len(e["new_leaf_path"]) == 1]
        nonroots = [e for e in recs if len(e["new_leaf_path"]) > 1]
        report["n_root"] += len(roots)
        report["n_nonroot"] += len(nonroots)
        for e in roots:
            dW0 = int(e["d_V"][0]) - 1       # root form: d_V(0) = d_W(0)+1
            if mo1 is not None and dW0 == mo1:
                report["root_dW_eq_m"] += 1
            else:
                report["root_dW_ne_m"].append(
                    {"profile": prof, "D": str(D), "dW0": dW0,
                     "m_old_Dm1": None if mo1 is None else mo1})
        for e in nonroots:
            # Q3: root witness existence for THIS U
            dU0 = int(e["d_U"][0])
            w1 = (mo1 is not None and mo1 >= dU0)      # gain >= +1
            w2 = (mo1 is not None and mo1 >= dU0 + 1)  # gain >= +2
            report["nonroot"].append(
                {"profile": prof, "D": str(D), "margin": e["margin"],
                 "dU0": dU0, "m_old_Dm1": None if mo1 is None else mo1,
                 "root_witness_gain1": w1, "root_witness_gain2": w2})

    # ---- C. domain map on a fresh batch ----
    import random
    rng = random.Random(43)
    vals = [Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(1),
            Fraction(2)]
    dom = {"hold": 0, "fail_below": 0, "fail_at_above": 0,
           "lower_hold": 0, "lower_fail": 0, "lower_na": 0}
    fails_below = []
    for _ in range(120):
        n = rng.choice((5, 6, 7))
        a = tuple(rng.choice(vals) for _ in range(n + 1))
        drip = ripple_delay(a)
        m_new = max_d0_by_delay(a, n + 1, cache)
        m_old = max_d0_by_delay(a[:n], n, cache)
        for D, mn in m_new.items():
            mo = m_old.get(D)
            if mo is None:
                continue
            if mn >= mo + 2:
                dom["hold"] += 1
            elif D <= drip:
                dom["fail_below"] += 1
                if len(fails_below) < 8:
                    fails_below.append({"profile": [str(x) for x in a],
                                        "D": str(D), "m_new": mn,
                                        "m_old": mo,
                                        "margin": str(D - drip)})
            else:
                dom["fail_at_above"] += 1
            mo1 = m_old.get(D - 1)
            if mo1 is None:
                dom["lower_na"] += 1
            elif mo1 >= mo + 1:
                dom["lower_hold"] += 1
            else:
                dom["lower_fail"] += 1
    report["domain"] = dom
    report["fails_below_examples"] = fails_below
    (OUT / "hypotheses_check.json").write_text(
        json.dumps(report, indent=1, default=str))

    print(f"H_plus2 failures on ext combos: {len(report['plus2_fail'])}")
    print(f"H_lower failures on ext combos: {len(report['lower_fail'])}")
    print(f"root cases: {report['n_root']}, d_W(0)==m(a_<n,D-1): "
          f"{report['root_dW_eq_m']}, mismatches: "
          f"{len(report['root_dW_ne_m'])}")
    print(f"non-root records: {report['n_nonroot']}, root-witness "
          f"gain>=+1: {sum(1 for r in report['nonroot'] if r['root_witness_gain1'])}, "
          f"gain>=+2: {sum(1 for r in report['nonroot'] if r['root_witness_gain2'])}")
    print(f"domain: {json.dumps(dom)}")
    print(f"fail-below examples: {json.dumps(fails_below[:3], default=str)}")


if __name__ == "__main__":
    main()
