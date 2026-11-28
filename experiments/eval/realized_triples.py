"""Realized tagged critical paths vs the N+d-2 bound.

Theorist's triple framework: admissible tagged triples (v,x,d).  The
intended lower bound is on REALIZED paths: every exact network has a
tagged critical path (leaf v, output x, path length d), and the claim
is cells(M) >= N+d-2 for that triple.  Arbitrary admissible triples
overshoot s_= (checked in tagged_triples.jsonl), so this script tests
the bound only on paths ACTUALLY realized by optimal networks.

Per reachable intermediate point (157 dataset points):
- enumerate optimal nets (delay == D, cost == s_=);
- all critical paths of every output at level D whose leaf v is tagged;
- for each realized triple: check s_= >= N+d-2 and record (v,x,d).

    ulimit -v 8388608 && .venv/bin/python -u \
        experiments/eval/realized_triples.py
"""
from __future__ import annotations

import json
import random
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")

from fronts.cellmap.model import F, evaluate_rows
from fronts.cellmap import all_networks
from tree_hypothesis_dense import profiles_for
from intermediate_pilot import pilot_profiles

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")

rng = random.Random(20261205)
PROFS = {}
for n in (8, 7, 6):
    for seed in range(6):
        for fam, a in profiles_for(n, rng):
            PROFS[f"n{n}_{fam}_s{seed}"] = tuple(F(x) for x in a)
for name, a in pilot_profiles():
    PROFS[name] = tuple(F(x) for x in a)
PROFS["colleague_d1prime"] = (F(0), F("3/2"), F(8), F("9/2"), F(7),
                              F(1), F("15/2"), F(5))


def crit_paths(rows, levels, n):
    """All critical paths per output: lists of cells (u, v)."""
    paths = {}

    def walk(x, y):
        srcs = [s for s in range(x + 1) if (rows[x] >> s) & 1 and s >= y]
        z = srcs[1] if len(srcs) > 1 else None
        if z is None or srcs[0] == x:
            return [[(y, x)]]
        left = levels[x][z]
        right = levels[z - 1][y]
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


def main():
    t0 = time.time()
    recs = [json.loads(l) for l in open(OUT / "zonal_certificates.jsonl")]
    out = []
    for r in recs:
        a = PROFS[r["profile"]]
        n = r["n"]
        D = Fraction(r["D"])
        s_eq = r["s_eq"]
        by_delay = {}
        for rows in all_networks(n):
            cost, outputs, levels = evaluate_rows(list(rows), a)
            d = max(outputs)
            if d == D:
                by_delay.setdefault(cost, []).append((rows, outputs, levels))
        if s_eq not in by_delay:
            continue
        realized = []
        for rows, outputs, levels in by_delay[s_eq]:
            tagged = [v for v in range(n) if (D - a[v]).denominator == 1]
            paths = crit_paths(rows, levels, n)
            for x in range(n):
                if outputs[x] != D:
                    continue
                for p in paths[x]:
                    leaf = p[-1][0]
                    if leaf not in tagged:
                        continue
                    d = len(p)
                    realized.append({
                        "v": leaf, "x": x, "d": d, "N+d-2": n + d - 2,
                        "bound_ok": s_eq >= n + d - 2,
                    })
        out.append({
            "profile": r["profile"], "D": r["D"], "n": n,
            "s_eq": s_eq, "q": r["q"],
            "n_realized": len(realized),
            "all_bounds_ok": all(t["bound_ok"] for t in realized),
            "max_Nd2_realized": max((t["N+d-2"] for t in realized),
                                    default=None),
            "realized": realized,
        })
        print(f"{r['profile']} D={r['D']}: realized={len(realized)} "
              f"ok={out[-1]['all_bounds_ok']} ({time.time()-t0:.0f}s)",
              flush=True)

    with open(OUT / "realized_triples.jsonl", "w") as fh:
        for o in out:
            fh.write(json.dumps(o) + "\n")
    bad = [o for o in out if not o["all_bounds_ok"]]
    lines = [
        "# Реализованные tagged-критические пути vs граница N+d-2",
        "",
        f"Точек: {len(out)}; нарушений s_= >= N+d-2 на реализованных "
        f"путях: {len(bad)}.",
        "",
    ]
    for o in bad[:10]:
        viol = [t for t in o["realized"] if not t["bound_ok"]]
        lines.append(f"- {o['profile']} D={o['D']} s_={o['s_eq']}: "
                     f"{[(t['v'], t['x'], t['d'], t['N+d-2']) for t in viol]}")
    tight = sum(1 for o in out
                if o["max_Nd2_realized"] is not None
                and o["max_Nd2_realized"] == o["q"])
    lines.append("")
    lines.append(f"max по реализованным N+d-2 == q: {tight}/{len(out)} точек")
    (OUT / "realized_triples_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
