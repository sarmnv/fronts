"""Enumerate ALL optimal networks of every front point (rounding study).

The networks themselves are profile-independent objects; only their
delays depend on the arrival profile (cost = number of cells does not).
So we enumerate all valid CellMaps of width N once, then for every
(profile, rounding-variant) pair recompute delays with integer scaling
and collect, per front point (D, s), the COMPLETE set of optimal
witnesses.  Storing all witnesses (not one arbitrary mapping choice)
is what makes any later mapping sound: mapping = re-evaluating a stored
network under a target profile, no re-enumeration needed.

Outputs: experiments/rounding/out/networks_<name>__<variant>.json
    {"profile": [...], "variant": ..., "points": [
        {"D": str, "size": int, "n_optimal": int,
         "networks": [[rows...], ...]}, ...]}
A point whose optimal set exceeds CAP keeps only the first CAP networks
and sets "truncated": true (then witness-set claims are void).

    ulimit -v 8388608 && MPLBACKEND=Agg .venv/bin/python \
        experiments/rounding/enumerate_optimal.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

from fronts.cellmap.enumerator import all_networks
from fronts.cellmap.model import F

sys.path.insert(0, str(Path(__file__).parent))
from build_rounding_fronts import variants     # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "out"
PROFILES_JSON = HERE.parent / "wd_profiles_n8.json"
CAP = 50_000


def scale_of(a):
    scale = 1
    for x in a:
        scale = scale * x.denominator // math.gcd(scale, x.denominator)
    return scale


def outputs(rows, a_int, unit):
    """per-row output levels L(x, 0), integer scaled"""
    n = len(a_int)
    levels = [None] * n
    for x in range(n):
        row = rows[x]
        lv = [None] * (x + 1)
        lv[x] = a_int[x]
        prev = x
        prev_lv = a_int[x]
        for y in range(x - 1, -1, -1):
            if not (row >> y) & 1:
                continue
            other = levels[prev - 1][y]
            cur = unit + (prev_lv if prev_lv >= other else other)
            lv[y] = cur
            prev_lv = cur
            prev = y
        levels[x] = lv
    return [lv[0] for lv in levels]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    profiles = json.loads(PROFILES_JSON.read_text())

    t0 = time.monotonic()
    nets = []
    for rows in all_networks(8):
        r = tuple(rows)
        nets.append((r, sum(x.bit_count() - 1 for x in r)))
    print(f"enumerated {len(nets)} networks [{time.monotonic()-t0:.1f}s]",
          flush=True)

    for entry in profiles:
        name = entry["name"].replace("/", "_")
        a0 = [F(x) for x in entry["profile"]]
        front_dump = json.loads((OUT / f"fronts_{name}.json").read_text())
        for tag, prof in variants(a0).items():
            scale = scale_of(prof)
            a_int = tuple(int(x * scale) for x in prof)
            # collect all optimal witnesses per front point
            points = []
            for p in front_dump["fronts"][tag]["points"]:
                if p["size"] is None:
                    continue
                points.append({"D": F(p["D"]), "size": p["size"],
                               "optimal": [], "truncated": False})
            key = {(pt["D"], pt["size"]): pt for pt in points}
            for rows, cost in nets:
                outs = outputs(rows, a_int, scale)
                d = max(outs)
                pt = key.get((Fraction(d, scale), cost))
                if pt is None:
                    continue
                if len(pt["optimal"]) < CAP:
                    pt["optimal"].append(list(rows))
                else:
                    pt["truncated"] = True
            rec = {
                "profile": [str(x) for x in prof],
                "variant": tag,
                "cap": CAP,
                "points": [
                    {"D": str(pt["D"]), "size": pt["size"],
                     "n_optimal": len(pt["optimal"]),
                     "truncated": pt["truncated"],
                     "networks": pt["optimal"]}
                    for pt in points],
            }
            fn = OUT / f"networks_{name}__{tag}.json"
            fn.write_text(json.dumps(rec))
            tot = sum(len(pt["optimal"]) for pt in points)
            tr = sum(1 for pt in points if pt["truncated"])
            print(f"{name:20s} {tag:8s} points={len(points):2d} "
                  f"optimal_networks={tot:7d} truncated_points={tr} "
                  f"[{time.monotonic()-t0:.0f}s]", flush=True)
    print("outputs in", OUT)


if __name__ == "__main__":
    main()
