"""D_eq / C_max computation scaling: N = 8..64.  THREE boundary
algorithms, per the draft and method_catalog:

  1. direct    -- memoized spectral recursion (fronts, default;
                  EqualityZoneAutomaton; witnesses recoverable);
  2. automaton -- capacity/horizontal automaton with output-sensitive
                  horizon (prefixgen_refactored/experiments/
                  arrival_shift/deq_capacity_automaton.py::deq_auto;
                  integer profiles only; the draft's explicit-state
                  spread-parameterized variant);
  3. pushdown  -- pushdown summaries, polynomial worst case.

Plus equality_front(a) (the full lattice the pipeline emits).  The
draft's verification note applies: all three must agree on C_max and
D_eq (completed runs only).  All probe profiles are integer-valued, so
the automaton applies.
Profiles: uniform, random mix, late block, ramp, W/D-like hump.

    ulimit -v 8388608 && .venv/bin/python -u \
        experiments/eval/deq_scaling.py
"""
from __future__ import annotations

import json
import random
import time
from fractions import Fraction
from pathlib import Path

import fronts.thresholds as th
from fronts.build import equality_front
import sys as _sys
_sys.path.insert(0, "/home/work/DSE/prefixgen_refactored/"
                    "experiments/arrival_shift")
from deq_capacity_automaton import deq_auto as _deq_auto

ROOT = Path("/home/work/DSE/fronts")
OUT = ROOT / "experiments/eval/out"
GRID = (8, 16, 24, 32, 40, 48, 56, 64)


def profiles(n, rng):
    return {
        "uniform": (Fraction(0),) * n,
        "rand": tuple(Fraction(rng.choice([0, 1, 2])) for _ in range(n)),
        "late": (Fraction(0),) * (3 * n // 4) + (Fraction(3),) * (n // 4),
        "ramp": tuple(Fraction(min(3, i * 4 // n)) for i in range(n)),
        "hump": tuple(Fraction(max(0, 3 - abs(2 * i - n) * 6 // n))
                      for i in range(n)),
    }


def main():
    rng = random.Random(21)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in GRID:
        for name, a in profiles(n, rng).items():
            row = {"n": n, "profile": name}
            for method in ("direct", "pushdown"):
                t0 = time.monotonic()
                try:
                    z = th.equality_zone(a, with_witnesses=False,
                                         method=method)
                    row[f"{method}_s"] = round(time.monotonic() - t0, 3)
                    row["c_max"] = z["C_max"]
                    if method == "direct":
                        row["d_eq_direct"] = int(z["D_eq"])
                except Exception as e:
                    row[f"{method}_s"] = None
                    row[f"{method}_err"] = f"{type(e).__name__}: {e}"
                print(f"n={n} {name:8s} {method}: "
                      f"{row[f'{method}_s']}s", flush=True)
            if all(x.denominator == 1 for x in a):
                t0 = time.monotonic()
                try:
                    r = _deq_auto([int(x) for x in a], selfcheck=False)
                    row["auto_s"] = round(time.monotonic() - t0, 3)
                    row["auto_U"] = r["U"]
                    row["auto_agrees"] = (r["D_eq"] == row.get("d_eq_direct")
                                          and r["C_max"] == row.get("c_max"))
                except Exception as e:
                    row["auto_s"] = None
                    row["auto_err"] = f"{type(e).__name__}: {e}"
                print(f"n={n} {name:8s} auto: {row['auto_s']}s "
                      f"U={row.get('auto_U')} "
                      f"agrees={row.get('auto_agrees')}", flush=True)
            t0 = time.monotonic()
            try:
                pts = equality_front(a)
                row["front_s"] = round(time.monotonic() - t0, 3)
                row["front_pts"] = len(pts)
            except Exception as e:
                row["front_s"] = None
                row["front_err"] = f"{type(e).__name__}: {e}"
            print(f"n={n} {name:8s} front: {row['front_s']}s "
                  f"({row.get('front_pts')} pts)", flush=True)
            rows.append(row)
            (OUT / "deq_scaling.json").write_text(json.dumps(rows, indent=1))
    print("DEQ_DONE", flush=True)


if __name__ == "__main__":
    main()
