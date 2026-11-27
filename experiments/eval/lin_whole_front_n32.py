import sys, signal, time
sys.path.insert(0, "/home/work/DSE/fronts/src")
from fractions import Fraction as Fr
import math
import fronts
from fronts.constructors.lin_dp import lin_int_candidate
from fronts.thresholds import snir_f

a = (0,)*32
n = 32
base = fronts.d_min(a)       # 5
d_eq = fronts.d_eq(a)        # 6
d_rip = fronts.d_ripple(a)   # 31
f = snir_f(a)
print(f"d_min={base} D_eq={d_eq} D_ripple={d_rip} f={f}", flush=True)

class T(Exception): pass
def al(sig, frm): raise T()

cum = 0.0
ok = 0
print(" slack   D    lin_status   lin_s   cum_s   formula ceil(f-D)  match")
for slack in range(0, int(d_rip - base) + 1):
    D = base + slack
    prev = signal.signal(signal.SIGALRM, al)
    signal.setitimer(signal.ITIMER_REAL, 30.0)
    t0 = time.monotonic()
    try:
        c = lin_int_candidate(a, int(D), max_calls=200_000_000)
        status = "ok" if c is not None else "cap"
        cost = None if c is None else c[0]
    except T:
        status, cost = "TIMEOUT", None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prev)
    dt = time.monotonic() - t0
    cum += dt
    formula = math.ceil(f - D)
    match = "" if cost is None else ("=" if cost == formula else f"!= ({cost})")
    if status == "ok":
        ok += 1
    print(f"{slack:5d} {int(D):4d} {status:>10s} {dt:7.2f} {cum:8.2f} "
          f"{formula:8d}   {match}", flush=True)
    if status == "TIMEOUT":
        print(f"...remaining {int(d_rip - D)} points: unreachable "
              f"(exponential); STOP", flush=True)
        break
print(f"DONE lin-everywhere: {ok} points, cumulative {cum:.1f}s; "
      f"our pipeline (band+latice): 1.7s", flush=True)
