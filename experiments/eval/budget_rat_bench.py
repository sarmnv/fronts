"""Rational budget fronts: certified oracle vs engineer mode (certify=False).

Per profile: wall time of build_budget_front(certify=True) vs
certify=False (real-Lin estimates, no LP/search), agreement of values,
point counts.  N = 8, 12, 16; several rational families.

    ulimit -v 8388608 && .venv/bin/python -u \
        experiments/eval/budget_rat_bench.py
"""
import json
import random
import time
from fractions import Fraction
from pathlib import Path

import sys
sys.path.insert(0, "/home/work/DSE/fronts/src")
from fronts.build import build_budget_front

OUT = Path("/home/work/DSE/fronts/experiments/eval/out")


def profiles(n, rng):
    q = lambda: Fraction(rng.choice([0, 1, 2, 3, 4]), 4)
    return {
        "quarters":  tuple(q() for _ in range(n)),
        "late_half": (Fraction(0),) * (3 * n // 4) + (Fraction(3, 2),) * (n // 4),
        "wd_shape":  tuple(Fraction(max(0, 3 - abs(2 * i - n) * 6 // n))
                           for i in range(n)),
    }


def main():
    rng = random.Random(13)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in (8, 12, 16):
        for name, a in profiles(n, rng).items():
            t0 = time.monotonic()
            fc = build_budget_front(a, timeout_s=30.0)
            tc = time.monotonic() - t0
            t0 = time.monotonic()
            fu = build_budget_front(a, certify=False)
            tu = time.monotonic() - t0
            cc = {str(p.D): p.size for p in fc.points}
            cu = {str(p.D): p.size for p in fu.points
                  if p.source == "lin_real_estimate"}
            agree = all(cc.get(d) == v for d, v in cu.items())
            n_est = len(cu)
            row = {"n": n, "profile": name,
                   "cert_s": round(tc, 2), "uncert_s": round(tu, 3),
                   "speedup": round(tc / tu, 1) if tu > 0 else None,
                   "est_points": n_est, "agree": agree,
                   "open_cert": sum(1 for p in fc.points if not p.certified)}
            rows.append(row)
            print(json.dumps(row), flush=True)
            (OUT / "budget_rat_bench.json").write_text(
                json.dumps(rows, indent=1))
    print("BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
