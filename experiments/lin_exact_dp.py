#!/usr/bin/env python3
"""Validation driver for the EXPERIMENTAL exact-delay Lin-DP.

The solver lives in fronts.constructors.lin_exact (see its docstring for
the idea and status); this script validates it:

Run:  .venv/bin/python experiments/lin_exact_dp.py [stage]
  stage 1 -- exhaustive validation vs brute force (small profiles);
             EXPECTED to show overestimates: the DP is not an exact
             oracle (see module docstring), only a witness constructor.
  stage 2 -- comparison vs certified exact points of db/
  stage 3 -- attack the open points of db/
"""
from __future__ import annotations

import sys
import time
from fractions import Fraction

from fronts.cellmap.model import evaluate_rows
from fronts.constructors.real_lin import INF
from fronts.constructors.lin_exact import (
    ExactLinSolver,
    exact_lin_candidate,
)


# ------------------------------------------------------------------ main

def stage1_exhaustive():
    from itertools import product

    from fronts.cellmap.enumerator import all_networks

    bad = 0
    checked = 0
    for n in range(2, 5):
        nets = all_networks(n)
        for values in product([0, Fraction(1, 2), 1, 2], repeat=n):
            a = [Fraction(v) for v in values]
            brute = {}
            for rows in nets:
                cost, outputs, _ = evaluate_rows(list(rows), a)
                dd = max(outputs)
                if dd not in brute or cost < brute[dd]:
                    brute[dd] = cost
            solver = ExactLinSolver(a, max_calls=500_000)
            for dd, s in sorted(brute.items()):
                got = solver.solve_exact(n, dd, (dd,), 0)
                got = None if got >= INF else got
                checked += 1
                if got != s:
                    bad += 1
                    print(f"  MISMATCH a={values} D={dd}: "
                          f"DP={got} brute={s}")
    print(f"stage1: {checked} точек, расхождений {bad}")


def stage2_db():
    import json
    from pathlib import Path

    db = Path(__file__).resolve().parent.parent / "db"
    ok = bad = skipped = 0
    for path in sorted(db.rglob("*.json")):
        rec = json.loads(path.read_text())
        if rec["kind"] != "exact":
            continue
        a = [Fraction(x) for x in rec["profile"]]
        for p in rec["points"]:
            if not p["certified"] or p["size"] is None:
                continue
            D = Fraction(p["D"])
            t0 = time.perf_counter()
            cand = exact_lin_candidate(a, D, max_calls=1_000_000)
            dt = time.perf_counter() - t0
            if cand is None:
                skipped += 1
                continue
            if cand[0] == p["size"]:
                ok += 1
            else:
                bad += 1
                print(f"  MISMATCH {path.name} D={D}: "
                      f"lin={cand[0]} certified={p['size']} ({dt:.1f}s)")
    print(f"stage2: совпало {ok}, расхождений {bad}, пропущено {skipped}")


def stage3_open():
    import json
    from pathlib import Path

    db = Path(__file__).resolve().parent.parent / "db"
    targets = []          # (name, profile, [open delays])
    for path in sorted(db.rglob("*.json")):
        if path.parent.parent.name != "exact":
            continue
        rec = json.loads(path.read_text())
        open_d = [Fraction(p["D"]) for p in rec["points"]
                  if not p["certified"]]
        if open_d:
            targets.append((f"{path.parent.name}/{path.stem}",
                            [Fraction(x) for x in rec["profile"]], open_d))
    for name, a, delays in targets:
        for D in delays:
            t0 = time.perf_counter()
            cand = exact_lin_candidate(a, D, max_calls=3_000_000)
            dt = time.perf_counter() - t0
            print(f"  {name} D={D}: "
                  f"{'size=' + str(cand[0]) if cand else 'None'} ({dt:.1f}s)",
                  flush=True)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "1"
    {"1": stage1_exhaustive, "2": stage2_db, "3": stage3_open}[stage]()
