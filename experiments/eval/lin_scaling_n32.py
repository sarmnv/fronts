import sys, signal, time
sys.path.insert(0, "/home/work/DSE/fronts/src")
from fractions import Fraction as Fr
import fronts
from fronts.constructors.lin_dp import lin_int_candidate

a = (0,)*32
base = fronts.d_min(a)
d_eq = fronts.d_eq(a)
print(f"d_min={base} D_eq={d_eq} w_def={d_eq-base}", flush=True)

class T(Exception): pass
def al(sig, frm): raise T()

for slack in range(0, 6):
    D = base + slack
    prev = signal.signal(signal.SIGALRM, al)
    signal.setitimer(signal.ITIMER_REAL, 60.0)
    t0 = time.monotonic()
    try:
        c = lin_int_candidate(a, int(D), max_calls=50_000_000)
        status = "ok" if c is not None else "cap"
        cost = None if c is None else c[0]
    except T:
        status, cost = "timeout", None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prev)
    dt = time.monotonic() - t0
    print(f"slack={slack} D={int(D)}: {status} {dt:7.2f}s cost={cost}",
          flush=True)
print("LIN32_DONE", flush=True)
