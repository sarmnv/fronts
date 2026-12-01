"""randq N=32, точки полосы дефекта через lin_candidate с max_calls=6M.

Сколько вызовов на самом деле нужно и сколько это времени?
Берёт несколько точек зоны дефекта (самые глубокие -- самые тяжёлые).
"""
import sys
import time

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")
from fractions import Fraction as F

from fronts.classify import classify
from fronts.constructors.real_lin import lin_candidate
from fixed_profiles import rational_profiles

a = tuple(F(x) for x in rational_profiles(32)["randq"])
zm = classify(a)
def_pts = sorted(zm.of_zone("deficiency"))
print(f"deficiency: {len(def_pts)} точек, D от {float(def_pts[0])} "
      f"до {float(def_pts[-1])}", flush=True)

# крайние глубокие (самые тяжёлые) + пара мелких для контраста
sample = def_pts[:2] + def_pts[-3:]
for d in sample:
    t0 = time.perf_counter()
    r = lin_candidate(a, d, exact=False, max_calls=6_000_000)
    dt = time.perf_counter() - t0
    if r is None:
        print(f"D={float(d):6.2f}: CAPPED и при 6M  ({dt:8.1f}s)",
              flush=True)
    else:
        print(f"D={float(d):6.2f}: cost={r[0]}  {dt:8.1f}s", flush=True)
print("LIN6M_DONE", flush=True)
