"""Runtime benchmark: specialized+general vs general-only exact fronts.

Paired comparison on identical profiles.  Variants:
  spec+gen  -- build_exact_front (equality lattice + tail DP + certified
               oracle with carried budget incumbents on the rest);
  gen-only  -- the certified oracle (LP lower bound + complete CellMap
               fallback) on every achievable delay, no zone algorithms,
               no cross-point carrying.
Both share the same replay/certification layer, exact rational
arithmetic, numba JIT (compile time excluded: a warmup call runs
before the timed section), per-point timeout, and the memory cap.

Metrics per (profile, variant): wall time, points, closed, open,
timeouts; the specialized variant additionally reports the oracle-call
count (points not covered by lattice/tail).  Timeout rate is reported
separately, never mixed into speedup; a timed-out baseline yields a
LOWER BOUND on speedup only.

    ulimit -v 8388608 && .venv/bin/python -u \
        experiments/eval/runtime_bench.py
"""
from __future__ import annotations

import json
import time
from fractions import Fraction
from pathlib import Path

from fronts.build import (_collapse_if_degenerate, _closure_upper,
                          _oracle_point, equality_front, tail_front)
from fronts.charge_lp.exact_front import certified_point
from fronts.classify import classify
from fronts.spectrum.critical_dp import Spectrum

ROOT = Path("/home/work/DSE/fronts")
OUT = ROOT / "experiments/eval/out"
TIMEOUT = 60.0
SIZES = {8: 8, 10: 8, 12: 8, 14: 4}


INTEGER_MODE = False


def gen_profiles():
    import random
    rng = random.Random(17)
    for n, count in SIZES.items():
        made = 0
        seen = set()
        while made < count:
            if INTEGER_MODE:
                vals = [Fraction(0), Fraction(1), Fraction(2), Fraction(3)]
            elif rng.random() < 0.5:
                vals = [Fraction(0), Fraction(1, 2), Fraction(1)]
            else:
                vals = [Fraction(0), Fraction(1, 2), Fraction(1),
                        Fraction(3, 2)]
            p = tuple(rng.choice(vals) for _ in range(n))
            if p in seen:
                continue
            seen.add(p)
            made += 1
            yield n, p


def run_spec_gen(p, n):
    from fronts.build import build_exact_front
    t0 = time.monotonic()
    front = build_exact_front(p, timeout_s=TIMEOUT)
    dt = time.monotonic() - t0
    pts = front.points
    return {"sec": round(dt, 2), "points": len(pts),
            "closed": sum(1 for q in pts if q.certified),
            "open": sum(1 for q in pts if not q.certified)}


def run_gen_only(p, n):
    zm = classify(p)
    spec = Spectrum(p)
    points, n_timeout = [], 0
    t0 = time.monotonic()
    for d in zm.delays:
        upper = _closure_upper(spec, d)
        try:
            rec = certified_point(p, d, upper=upper, timeout_s=TIMEOUT)
        except MemoryError:
            rec = {"status": "open", "cost": None, "rows": None,
                   "lower": None}
        if rec["status"] in ("timeout", "lp_timeout"):
            n_timeout += 1
        pt = _collapse_if_degenerate(_oracle_point(p, d, rec, exact=True))
        if pt.source != "residual_rejected":
            points.append(pt)
    dt = time.monotonic() - t0
    return {"sec": round(dt, 2), "points": len(points),
            "closed": sum(1 for q in points if q.certified),
            "open": sum(1 for q in points if not q.certified),
            "timeouts": n_timeout}


def warmup():
    from fronts.fallback.search import cellmap_optimize
    cellmap_optimize([0, Fraction(1, 2), 1, 0], Fraction(5, 2), exact=True)


def main():
    global INTEGER_MODE
    import sys as _sys
    if "--integer" in _sys.argv:
        INTEGER_MODE = True
    OUT.mkdir(exist_ok=True)
    warmup()                         # numba JIT outside the timed section
    rows = []
    for n, p in gen_profiles():
        r_gen = run_gen_only(p, n)
        r_spec = run_spec_gen(p, n)
        speedup = (round(r_gen["sec"] / r_spec["sec"], 2)
                   if r_spec["sec"] > 0 else None)
        row = {"n": n, "profile": [str(x) for x in p],
               "gen_only": r_gen, "spec_gen": r_spec, "speedup": speedup}
        rows.append(row)
        fn = OUT / ("runtime_bench_integer.json" if INTEGER_MODE
                    else "runtime_bench.json")
        fn.write_text(json.dumps(rows, indent=1))
        print(f"n={n} gen_only={r_gen['sec']:8.1f}s (open {r_gen['open']}, "
              f"to {r_gen.get('timeouts', 0)}) "
              f"spec+gen={r_spec['sec']:8.1f}s (open {r_spec['open']}) "
              f"speedup={speedup}", flush=True)
    print("BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
