"""Witness-set spread at 4x4: how much do OPTIMAL networks of one
abstract front point differ after technology mapping?

Bounds the severity of the single-witness protocol: for every abstract
point (profile, variant, D, size) we have ALL its optimal networks
(exhaustive enumeration) and every one of them mapped through the same
yosys+emap+STA+iverilog pipeline.  For each point with >=2 valid mapped
witnesses we report the spread of (sta_delay, emap_area); aggregate
statistics follow.

Pure post-processing of out_map/tech_map_results.json.

    .venv/bin/python experiments/rounding/witness_spread.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
RES = HERE / "out_map" / "tech_map_results.json"


def main():
    res = json.loads(RES.read_text())
    valid = [r for r in res if r.get("iverilog_ok") and r.get("sta_delay")]
    groups = defaultdict(list)
    for r in valid:
        groups[(r["profile"], r["variant"], r["point"])].append(r)
    n_multi = 0
    spread_delay, spread_area = [], []
    per_point = []
    for key, rs in groups.items():
        if len(rs) < 2:
            continue
        n_multi += 1
        ds = [r["sta_delay"] for r in rs]
        ars = [r["emap_area"] for r in rs]
        sd = max(ds) - min(ds)
        sa = max(ars) - min(ars)
        spread_delay.append(sd)
        spread_area.append(sa)
        per_point.append((key, len(rs), sd, sa))
    per_point.sort(key=lambda x: -x[2])
    print(f"points with >=2 valid mapped witnesses: {n_multi}")
    if spread_delay:
        import statistics as st
        print(f"sta_delay spread: max={max(spread_delay):.4f}ns "
              f"median={st.median(spread_delay):.4f}ns "
              f"mean={st.mean(spread_delay):.4f}ns")
        print(f"emap_area spread: max={max(spread_area):.3f} "
              f"median={st.median(spread_area):.3f} "
              f"mean={st.mean(spread_area):.3f}")
        print("\nworst 8 points by delay spread:")
        for key, n, sd, sa in per_point[:8]:
            print(f"  {key[0]:22s} {key[1]:8s} pt{key[2]:<3d} n={n} "
                  f"d_delay={sd:.4f}ns d_area={sa:.3f}")
    (HERE / "out_map" / "witness_spread.json").write_text(json.dumps(
        [{"name": k[0], "variant": k[1], "point": k[2], "n_witnesses": n,
          "spread_delay_ns": sd, "spread_area": sa}
         for k, n, sd, sa in per_point], indent=1))


if __name__ == "__main__":
    main()
