import sys, time
from fractions import Fraction as Fr
sys.path.insert(0, "/home/work/DSE/prefix_fronts/src")
from multipliers.compressors import CompressorTree
from fronts.build import (equality_front, tail_front, _oracle_point,
                          _collapse_if_degenerate, _closure_upper)
from fronts.classify import classify
from fronts.spectrum.critical_dp import Spectrum
from fronts.cellmap.model import F

PDK_D_HA = {"nangate45": Fr(5, 8)}
tree = CompressorTree(8, "wallace", d_FA=Fr(1), d_HA=PDK_D_HA["nangate45"],
                      d_pg=PDK_D_HA["nangate45"])
p = tuple(F(x) for x in tree.arrival_profile())
zm = classify(p)
spec = Spectrum(p)
covered = {pt.D for pt in equality_front(p) + tail_front(p)}
print("spectrum:", len(zm.delays), "covered:", len(covered), flush=True)
todo = [d for d in zm.delays if d not in covered]
print("oracle points:", len(todo), flush=True)

from fronts.charge_lp.exact_front import certified_point
for d in todo:
    t0 = time.monotonic()
    upper = _closure_upper(spec, d)
    rec = certified_point(p, d, upper=upper, timeout_s=60.0)
    pt = _collapse_if_degenerate(_oracle_point(p, d, rec, exact=True))
    print(f"D={d} status={pt.status} size={pt.size} "
          f"[{time.monotonic()-t0:.1f}s]", flush=True)
