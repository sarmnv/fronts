"""Build exact fronts for the 8x8 rounding study (adder width N=16).

For each (tree, PDK) Wallace/Dadda profile of the 8x8 compressor-tree
multiplier (CompressorTree(8)) and each rounding variant (original,
ceil, floor, nearest) build the certified exact front with a per-point
timeout.  Intermediate points that do not certify in time stay open
with their certified bracket AND their incumbent witness (the witness
is mapped downstream regardless).

Outputs: experiments/rounding8/out/fronts_<tree>_<pdk>__<variant>.json

    ulimit -v 8388608 && .venv/bin/python -u experiments/rounding8/build_fronts8.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path("/home/work/DSE/fronts")
OUT = ROOT / "experiments/rounding8/out"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, "/home/work/DSE/prefix_fronts/src")

from multipliers.compressors import CompressorTree  # noqa: E402

from fronts.build import (_collapse_if_degenerate, _closure_upper,
                          _oracle_point, equality_front, tail_front)
from fronts.charge_lp.exact_front import certified_point
from fronts.classify import classify
from fronts.spectrum.critical_dp import Spectrum  # noqa: E402

PDKS = {"nangate45": Fraction(5, 8), "asap7": Fraction(46, 47)}
TREES = ("wallace", "dadda")
TIMEOUT = 30.0


def ceil_fr(x):
    return Fraction(-(-x.numerator // x.denominator))


def floor_fr(x):
    return Fraction(x.numerator // x.denominator)


def nearest_fr(x):
    return floor_fr(x + Fraction(1, 2))


def variants(a):
    return {"original": a,
            "ceil": tuple(ceil_fr(x) for x in a),
            "floor": tuple(floor_fr(x) for x in a),
            "nearest": tuple(nearest_fr(x) for x in a)}


def build_one(prof):
    p = tuple(Fraction(x) for x in prof)
    zm = classify(p)
    spec = Spectrum(p)
    points = []
    points.extend(equality_front(p))
    points.extend(tail_front(p))
    covered = {pt.D for pt in points}
    rejected = 0
    for d in zm.delays:
        if d in covered:
            continue
        upper = _closure_upper(spec, d)
        try:
            rec = certified_point(p, d, upper=upper, timeout_s=TIMEOUT)
        except MemoryError:
            continue                    # honest open point, no witness
        pt = _collapse_if_degenerate(_oracle_point(p, d, rec, exact=True))
        if pt.source == "residual_rejected":
            rejected += 1
            continue
        points.append(pt)
    points.sort(key=lambda pt: pt.D)
    return {"profile": [str(x) for x in p],
            "points": [{"D": str(pt.D), "size": pt.size,
                        "certified": pt.certified, "source": pt.source,
                        "status": pt.status, "lower": pt.lower,
                        "upper": pt.upper,
                        "witness": list(pt.witness) if pt.witness else None}
                       for pt in points],
            "residual_rejected": rejected}


def main():
    for tree in TREES:
        for pdk, d_ha in PDKS.items():
            ct = CompressorTree(8, tree, d_FA=Fraction(1), d_HA=d_ha,
                                d_pg=d_ha)
            base = ct.arrival_profile()
            for tag, prof in variants(base).items():
                name = f"{tree}_{pdk}__{tag}"
                fn = OUT / f"fronts_{name}.json"
                if fn.exists():
                    print(f"skip {name}", flush=True)
                    continue
                t0 = time.monotonic()
                rec = build_one(prof)
                dt = time.monotonic() - t0
                n_open = sum(1 for p in rec["points"] if not p["certified"])
                fn.write_text(json.dumps(rec, indent=1))
                print(f"{name}: pts={len(rec['points'])} open={n_open} "
                      f"[{dt:.0f}s]", flush=True)
    print("FRONTS_DONE", flush=True)


if __name__ == "__main__":
    main()
