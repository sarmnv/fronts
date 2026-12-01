"""Один профиль N=32 через lin_candidate: время каждой точки по глубине.

Использование: lin32_one_profile.py [profile] [exact]
По умолчанию: profile=head, exact=0 (бюджетный квадрант).
Результат: out/lin32_<profile>_<quad>.json + таблица в stdout.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")
from fractions import Fraction as F

from fronts.build import build_budget_front, build_exact_front
from fronts.cellmap.model import evaluate_rows
from fronts.constructors.real_lin import lin_candidate
from fixed_profiles import integer_profiles

N = 32
PER_POINT_TIMEOUT_S = 60.0
LIN_MAX_CALLS = 3_000_000
OUT = Path("/home/work/DSE/fronts/experiments/eval/out")


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "head"
    exact = len(sys.argv) > 2 and sys.argv[2] not in ("0", "false")
    a = tuple(F(x) for x in integer_profiles(N)[name])
    quad = "exact" if exact else "budget"
    f = (build_exact_front if exact else build_budget_front)(a)
    delays = sorted({p.D for p in f.points})
    rows = []
    total = 0.0
    print(f"profile={name} N={N} quadrant={quad} points={len(delays)}",
          flush=True)
    print(f"{'D':>4s} {'cost':>6s} {'time_s':>9s} {'cum_s':>9s}", flush=True)
    for d in delays:
        t0 = time.perf_counter()
        r = lin_candidate(a, d, exact=exact, max_calls=LIN_MAX_CALLS)
        dt = time.perf_counter() - t0
        total += dt
        cost = None
        if r is not None:
            c, outputs, _ = evaluate_rows(list(r[1]), a)
            ok = (c == r[0] and (max(outputs) <= d if not exact
                                 else max(outputs) == d))
            cost = r[0] if ok else None
        rows.append({"D": str(d), "cost": str(cost), "time_s": round(dt, 4)})
        print(f"{float(d):4.0f} {str(cost):>6s} {dt:9.3f} {total:9.3f}",
              flush=True)
    out = OUT / f"lin32_{name}_{quad}.json"
    out.write_text(json.dumps({"profile": name, "n": N, "quad": quad,
                               "exact": exact, "points": rows}, indent=1))
    print(f"LIN32_DONE total={total:.3f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
