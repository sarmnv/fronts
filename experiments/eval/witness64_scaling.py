"""§3a quadrant_scaling: N=64 со свидетелями, три квадранта (замер «ноут»).

Воспроизводит таблицу §3a docs/quadrant_scaling.md:
  бюджет×integer, точный×integer (uniform/bell/rand_dense/late),
  бюджет×rational engineer (head+1/2, bell+1/2, rand+1/2).
"""
import random
import sys
import time
from collections import Counter
from fractions import Fraction as Fr

sys.path.insert(0, "/home/work/DSE/fronts/src")
from fronts.build import build_budget_front, build_exact_front

n = 64
rng = random.Random(7)
int_profiles = {
    "uniform":    (0,) * n,
    "bell":       tuple(min(i, n - 1 - i, 4) for i in range(n)),
    "rand_dense": tuple(rng.choice([0, 1, 2, 3]) for _ in range(n)),
    "late":       (0,) * (3 * n // 4) + (3,) * (n // 4),
}


def half(v):
    return Fr(2 * v + 1, 2)


rng41 = random.Random(41)
base = [rng41.randint(0, 12) for _ in range(n)]
c = (n - 1) / 2
rat_profiles = {
    "head+1/2": tuple(half(v) for v in sorted(base, reverse=True)),
    "bell+1/2": tuple(half(int(12 * (1 - abs(i - c) / max(c, 1)))) for i in range(n)),
    "rand+1/2": tuple(half(v) for v in base),
}


def row(quad, name, f, dt):
    wit = sum(1 for p in f.points if p.witness is not None)
    op = sum(1 for p in f.points if not p.certified)
    src = Counter(p.source for p in f.points)
    print(f"{quad:26s} {name:10s}: {dt:6.1f}s pts={len(f.points)} "
          f"wit={wit}/{len(f.points)} open={op} {dict(src)}", flush=True)


for name, a in int_profiles.items():
    a = tuple(Fr(x) for x in a)
    t0 = time.monotonic()
    f = build_budget_front(a, allow_oracle=False, with_witnesses=True)
    row("бюджет×integer", name, f, time.monotonic() - t0)

for name, a in int_profiles.items():
    a = tuple(Fr(x) for x in a)
    t0 = time.monotonic()
    f = build_exact_front(a, with_witnesses=True)
    row("точный×integer", name, f, time.monotonic() - t0)

for name, a in rat_profiles.items():
    t0 = time.monotonic()
    f = build_budget_front(a, certify=False, allow_oracle=False,
                           with_witnesses=True)
    row("бюджет×rational(eng)", name, f, time.monotonic() - t0)

print("WIT64_DONE", flush=True)
