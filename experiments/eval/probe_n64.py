import sys, time
sys.path.insert(0, "/home/work/DSE/fronts/src")
import random
import fronts
from fronts.build import build_budget_front

rng = random.Random(5)
cases = {
    "uniform":    (0,)*64,
    "rand_mix":   tuple(rng.choice([0,1,2,3]) for _ in range(64)),
    "late_block": (0,)*48 + (3,)*16,
    "ramp":       tuple(min(3, i//12) for i in range(64)),
    "wd_shape":   tuple(min(3, abs(32 - i)//6) for i in range(64)),
}
for name, a in cases.items():
    w = fronts.d_eq(a) - fronts.d_min(a)
    t0 = time.monotonic()
    f = build_budget_front(a)
    dt = time.monotonic() - t0
    srcs = {}
    for p in f.points:
        srcs[p.source] = srcs.get(p.source, 0) + 1
    print(f"{name:12s} w_def={str(w):>4s} {dt:7.2f}s pts={len(f.points)} "
          f"{srcs} complete={f.complete}", flush=True)
print("PROBE64_DONE", flush=True)
