"""Refine the open points of the 8x8 original fronts (rounding study)."""
import json, sys, time
from pathlib import Path

ROOT = Path("/home/work/DSE/fronts")
OUT = ROOT / "experiments/rounding8/out"
sys.path.insert(0, str(ROOT / "src"))

from fronts.build import refine_front
from fronts.store import _front_from_json

for tree in ("wallace", "dadda"):
    for pdk in ("nangate45", "asap7"):
        name = f"{tree}_{pdk}__original"
        fn = OUT / f"fronts_{name}.json"
        rec = json.loads(fn.read_text())
        rec.setdefault("kind", "exact"); rec.setdefault("thresholds", {})
        front = _front_from_json(rec)
        open_before = sum(1 for p in front.points if not p.certified)
        if not open_before:
            print(f"{name}: already complete", flush=True)
            continue
        t0 = time.monotonic()
        front, closed = refine_front(front, timeout_s=300.0)
        open_after = sum(1 for p in front.points if not p.certified)
        rec = {"profile": rec["profile"],
               "points": [{"D": str(p.D), "size": p.size,
                           "certified": p.certified, "source": p.source,
                           "status": p.status, "lower": p.lower,
                           "upper": p.upper,
                           "witness": list(p.witness) if p.witness else None}
                          for p in front.points],
               "residual_rejected": rec.get("residual_rejected", 0)}
        fn.write_text(json.dumps(rec, indent=1))
        print(f"{name}: closed={closed} open {open_before} -> {open_after} "
              f"[{time.monotonic()-t0:.0f}s]", flush=True)
print("REFINE8_DONE", flush=True)
