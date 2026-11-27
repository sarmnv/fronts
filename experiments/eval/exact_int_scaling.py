"""Exact INTEGER fronts: firm timing at N = 16/32/64 (quadrant table)."""
import sys, time, random
sys.path.insert(0, "/home/work/DSE/fronts/src")
from fractions import Fraction as Fr
from fronts.build import build_exact_front

rng = random.Random(33)
for n in (16, 32, 64):
    cases = {
        "uniform": (Fr(0),) * n,
        "rand":    tuple(Fr(rng.choice([0, 1, 2, 3])) for _ in range(n)),
        "late":    (Fr(0),) * (3 * n // 4) + (Fr(3),) * (n // 4),
    }
    for name, a in cases.items():
        t0 = time.monotonic()
        f = build_exact_front(a, timeout_s=60.0)
        dt = time.monotonic() - t0
        op = sum(1 for p in f.points if not p.certified)
        print(f"n={n} {name:8s}: {dt:7.1f}s pts={len(f.points)} open={op}",
              flush=True)
print("EXINT_DONE", flush=True)
