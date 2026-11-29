import sys, time, random
sys.path.insert(0, "src")
from fractions import Fraction as Fr
from collections import Counter
from fronts.build import build_budget_front

n = int(sys.argv[1]) if len(sys.argv) > 1 else 128
rng = random.Random(11)
profiles = {
    "uniform": (0,) * n,
    "head":    (4,) + (0,) * (n - 1),
    "bell":    tuple(min(i, n - 1 - i, 4) for i in range(n)),
    "late":    (0,) * (3 * n // 4) + (3,) * (n // 4),
    "rand":    tuple(rng.choice([0, 1, 2, 3]) for _ in range(n)),
}
for name, a in profiles.items():
    a = tuple(Fr(x) for x in a)
    t0 = time.monotonic()
    f = build_budget_front(a, allow_oracle=False)
    dt = time.monotonic() - t0
    src = Counter(p.source for p in f.points)
    print(f"{name:8s}: {dt:7.1f}s pts={len(f.points)} complete={f.complete} "
          f"{dict(src)}", flush=True)
print("BUDINT128_DONE")
