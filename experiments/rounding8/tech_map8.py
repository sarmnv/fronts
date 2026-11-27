"""Technology mapping of the 8x8 rounding-study fronts.

Maps every saved front point that carries a witness (certified points
and incumbents of open points alike) through the prefix_fronts wd_map
pipeline (65536-pair sim -> yosys -> mockturtle emap -> OpenSTA ->
iverilog).  Per-network results are cached under out_map/<pdk>/; the
aggregate lands in out_map/tech_map_results.json.

    ulimit -v 8388608 && .venv/bin/python -u experiments/rounding8/tech_map8.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path("/home/work/DSE/fronts")
FRONTS = ROOT / "experiments/rounding8/out"
OUT = ROOT / "experiments/rounding8/out_map"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, "/home/work/DSE/prefix_fronts/src")
sys.path.insert(0, "/home/work/DSE/prefix_fronts/scripts")

from wd_map import map_one  # noqa: E402

VARIANTS = ("original", "ceil", "floor", "nearest")


def main():
    results = []
    for tree in ("wallace", "dadda"):
        for pdk in ("nangate45", "asap7"):
            for tag in VARIANTS:
                name = f"{tree}_{pdk}__{tag}"
                fn = FRONTS / f"fronts_{name}.json"
                if not fn.exists():
                    print(f"missing front {name}", flush=True)
                    continue
                rec = json.loads(fn.read_text())
                for pi, pt in enumerate(rec["points"]):
                    if not pt.get("witness"):
                        continue
                    outdir = OUT / pdk / f"{name}_p{pi}"
                    res_file = outdir / "result.json"
                    t0 = time.monotonic()
                    if res_file.exists():
                        log = json.loads(res_file.read_text())
                    else:
                        try:
                            log = map_one(pdk, tree, f"{tag}_p{pi}",
                                          pt["witness"], outdir)
                        except Exception as e:      # tool crash: record, go on
                            log = {"error": f"{type(e).__name__}: {e}"}
                    dt = time.monotonic() - t0
                    log.update({"name": name, "variant": tag, "point": pi,
                                "D": pt["D"], "size": pt["size"],
                                "certified": pt["certified"],
                                "map_s": round(dt, 1)})
                    results.append(log)
                    print(f"{name} p{pi}: D={pt['D']} "
                          f"sta={log.get('sta_delay')} area={log.get('emap_area')} "
                          f"iv={log.get('iverilog_ok')} err={log.get('error')} "
                          f"[{dt:.1f}s]", flush=True)
    (OUT / "tech_map_results.json").write_text(json.dumps(results, indent=1))
    print("MAP_DONE", len(results), flush=True)


if __name__ == "__main__":
    main()
