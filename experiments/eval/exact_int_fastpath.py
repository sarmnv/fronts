"""Exact INTEGER fronts via the theorem path (no LP): scaling N=128."""
import sys, time, random
sys.path.insert(0, "/home/work/DSE/fronts/src")
from fractions import Fraction as Fr
from collections import Counter
from fronts.build import build_exact_front, tail_front
from fronts.classify import classify

n = int(sys.argv[1]) if len(sys.argv) > 1 else 128
rng = random.Random(7)
profiles = {
    "uniform":    (0,) * n,
    "bell":       tuple(min(i, n - 1 - i, 4) for i in range(n)),
    "rand_dense": tuple(rng.choice([0, 1, 2, 3]) for _ in range(n)),
    "late":       (0,) * (3 * n // 4) + (3,) * (n // 4),
}
for name, a in profiles.items():
    a = tuple(Fr(x) for x in a)
    zm = classify(a)
    zones = {z: len(zm.of_zone(z)) for z in ("deficiency", "equality", "intermediate", "tail")}
    t0 = time.monotonic(); tf = tail_front(a); t1 = time.monotonic()
    t2 = time.monotonic(); f = build_exact_front(a); t3 = time.monotonic()
    src = Counter(p.source for p in f.points)
    print(f"{name:11s} zones={zones} tail_dp={t1-t0:.3f}s ({len(tf)} pts) | "
          f"front={t3-t2:.2f}s pts={len(f.points)} "
          f"open={sum(1 for p in f.points if not p.certified)} {dict(src)}", flush=True)
print("EXINT_FAST_DONE", flush=True)
