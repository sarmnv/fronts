import sys, time
sys.path.insert(0, "/home/work/DSE/fronts/src")
from fractions import Fraction as Fr
from fronts.build import build_exact_front

cases = {
    "late_half":   (0,)*10 + (Fr(3,2),)*4,
    "spike_mid":   (0,0,0,5,0,0,0,0,0,0,0,0,0,0),
    "quarters":    (Fr(1,4),0,Fr(3,4),0,1,0,Fr(1,4),Fr(1,2),0,Fr(3,4),0,1,0,Fr(1,2)),
    "threejump":   (0,0,0,0,Fr(5,2),Fr(5,2),0,0,3,0,0,Fr(5,2),0,0),
}
for name, a in cases.items():
    t0 = time.monotonic()
    f = build_exact_front(a, timeout_s=60.0)
    dt = time.monotonic() - t0
    op = sum(1 for p in f.points if not p.certified)
    to = sum(1 for p in f.points if not p.certified and p.witness)
    print(f"{name:12s}: {dt:6.1f}s pts={len(f.points)} open={op}", flush=True)
print("PROBE_DONE", flush=True)
