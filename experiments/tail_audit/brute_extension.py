"""Brute-force check of the tree-extension step (review 2026-11-27, item 2).

Statement under audit: for every tree U on inputs 0..n-1 with
D_U(a) = D > D_ripple(a_0,...,a_n) there exists a tree V on 0..n with
    D_V(a) = D   and   d_V(0) >= d_U(0) + 1.

Brute force over small n, rational (half/quarter) profiles, exact
arithmetic.  D_U is computed with the arrivals of U's own inputs
(a_0..a_{n-1}); the threshold uses the extended profile's ripple, per
the statement's letter.  A failing U is a counterexample to the
extension lemma (it would break the lower-bound route but not yet the
formula itself).  All timestamps exact rationals.

    ulimit -v 8388608 && .venv/bin/python \
        experiments/tail_audit/brute_extension.py
"""
from __future__ import annotations

import json
import math
import time
from fractions import Fraction
from pathlib import Path

from fronts.cellmap.enumerator import all_networks
from fronts.cellmap.model import F
from fronts.tail_exact.tail_dp import ripple_delay

HERE = Path(__file__).parent
OUT = HERE / "out"


def scale_of(a):
    scale = 1
    for x in a:
        scale = scale * x.denominator // math.gcd(scale, x.denominator)
    return scale


def levels_full(rows, a_int, unit):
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


def d_T0(rows):
    n = len(rows)
    cur = n - 1
    d = 0
    while cur >= 1:
        mask = rows[cur] >> 1
        if not mask:
            break
        z = (mask & -mask).bit_length()
        d += 1
        cur = z - 1
    return d


def max_output(rows, a_int, unit):
    return max(lv[0] for lv in levels_full(rows, a_int, unit))


THRESHOLD = "extended"


def main():
    global THRESHOLD
    import sys as _sys
    if "--own" in _sys.argv:
        THRESHOLD = "own"
    import random
    rng = random.Random(23)
    samples = 40
    certs = []
    stats = []
    for n in (4, 5, 6, 7):                    # U width; V width n+1 <= 8
        t0 = time.monotonic()
        nets_u = list(all_networks(n))
        nets_v = list(all_networks(n + 1))
        vals = [Fraction(0), Fraction(1, 4), Fraction(1, 2),
                Fraction(3, 4), Fraction(1)]
        n_checked = n_fail = 0
        for _ in range(samples):
            a = tuple(rng.choice(vals) for _ in range(n + 1))
            scale = scale_of(a)
            a_int = tuple(int(x * scale) for x in a)
            aU_int = a_int[:n]
            drip_full = (ripple_delay(a) if THRESHOLD == "extended"
                         else ripple_delay(a[:n]))
            # V side: max d0 per full delay under the full profile
            best_v = {}
            for rows in nets_v:
                dv = max_output(rows, a_int, scale)
                d0 = d_T0(rows)
                if d0 > best_v.get(dv, -1):
                    best_v[dv] = d0
            for rows in nets_u:
                du = max_output(rows, aU_int, scale)
                if Fraction(du, scale) <= drip_full:
                    continue
                n_checked += 1
                d0u = d_T0(rows)
                need = d0u + 1
                if best_v.get(du, -1) < need:
                    n_fail += 1
                    certs.append({
                        "n": n, "profile": [str(x) for x in a],
                        "D_U": str(Fraction(du, scale)),
                        "d_ripple_full": str(drip_full),
                        "d0_U": d0u,
                        "best_d0_V_at_D": best_v.get(du),
                        "U_rows": list(rows)})
                    print("EXT-COUNTEREXAMPLE", json.dumps(certs[-1])[:300],
                          flush=True)
        st = {"n": n, "samples": samples, "U_checked": n_checked,
              "failures": n_fail, "sec": round(time.monotonic() - t0, 1)}
        stats.append(st)
        print(json.dumps(st), flush=True)
    (OUT / "extension_certificates.json").write_text(
        json.dumps(certs, indent=1))
    (OUT / "extension_stats.json").write_text(json.dumps(stats, indent=1))
    print("done, certificates:", len(certs))


if __name__ == "__main__":
    main()
