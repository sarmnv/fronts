"""Probe: 8x8 rounding study -- one front + one technology mapping."""
import json, sys, time
from fractions import Fraction as Fr
from pathlib import Path

ROOT = Path("/home/work/DSE/fronts")
OUT = ROOT / "experiments/rounding8/out"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, "/home/work/DSE/prefix_fronts/src")
sys.path.insert(0, "/home/work/DSE/prefix_fronts/scripts")

from multipliers.compressors import CompressorTree
from fronts.build import build_exact_front

PDK_D_HA = {"nangate45": Fr(5, 8), "asap7": Fr(46, 47)}

tree = CompressorTree(8, "wallace", d_FA=Fr(1), d_HA=PDK_D_HA["nangate45"],
                      d_pg=PDK_D_HA["nangate45"])
a = tree.arrival_profile()
print("profile (16):", [str(x) for x in a])

t0 = time.monotonic()
front = build_exact_front(a)
dt = time.monotonic() - t0
pts = [(str(p.D), p.size, p.certified, p.source) for p in front.points]
open_pts = [p for p in pts if p[2] is False]
print(f"front: {len(pts)} points, {dt:.0f}s, open={len(open_pts)}")
print("thresholds:", front.thresholds)

# save full front json (witnesses included)
rec = {"profile": [str(x) for x in a], "thresholds": front.thresholds,
       "complete": front.complete,
       "points": [{"D": str(p.D), "size": p.size, "certified": p.certified,
                   "source": p.source, "status": p.status,
                   "lower": p.lower, "upper": p.upper,
                   "witness": list(p.witness) if p.witness else None}
                  for p in front.points]}
(OUT / "front_wallace_nangate45__original.json").write_text(json.dumps(rec, indent=1))

# map the first certified oracle point (deterministic witness rule)
cand = next(p for p in front.points if p.witness and p.size is not None)
print("mapping point D=", cand.D, "size=", cand.size)
from wd_map import map_one
t0 = time.monotonic()
log = map_one("nangate45", "wallace", "probe", list(cand.witness),
              OUT / "map_probe")
dt = time.monotonic() - t0
print(f"map_one: {dt:.1f}s sta_delay={log.get('sta_delay')} "
      f"emap_area={log.get('emap_area')} sim={log.get('sim_ok')} "
      f"iverilog={log.get('iverilog_ok')}")
