"""Map rounded-optimal networks onto the original profile; size regret.

Protocol (per the rounding-study discussion): the point (D, s) of the
front is unique, optimal networks are not.  So for every rounding
variant we take ALL its optimal networks (enumerated exhaustively for
N=8, see enumerate_optimal.py), re-evaluate each under the ORIGINAL
profile a, and compare its (unchanged) size with the original front at
the achieved delay D:
    Delta_exact  = size - s_= (D; a)    (>0: not exact-optimal after map)
    Delta_budget = size - s_<= (D; a)   (>0: worse than the budget front)
Every network is a legitimate outcome of "solve the rounded problem
optimally", so the regret RANGE over all optimal witnesses is the
honest summary -- no arbitrary single-witness mapping.

    .venv/bin/python experiments/rounding/map_regret.py
"""
from __future__ import annotations

import csv
import json
import math
from fractions import Fraction
from pathlib import Path

from fronts.cellmap.model import F, evaluate_rows

HERE = Path(__file__).parent
OUT = HERE / "out"
PROFILES = ["wallace_nangate45", "wallace_asap7",
            "dadda_nangate45", "dadda_asap7"]
VARIANTS = ["original", "ceil", "floor", "nearest"]


def exact_and_budget_maps(front: dict):
    """D(Fraction) -> exact size; and budget prefix-min over D asc."""
    exact = {}
    for p in front["points"]:
        if p["size"] is not None:
            exact[F(p["D"])] = p["size"]
    budget, best = {}, math.inf
    for d in sorted(exact):
        best = min(best, exact[d])
        budget[d] = best
    return exact, budget


def main() -> None:
    rows_out = []
    for name in PROFILES:
        a0 = [F(x) for x in json.loads(
            (OUT / f"fronts_{name}.json").read_text())["profile"]]
        orig = json.loads((OUT / f"fronts_{name}.json").read_text())
        exact, budget = exact_and_budget_maps(orig["fronts"]["original"])
        for tag in VARIANTS:
            rec = json.loads((OUT / f"networks_{name}__{tag}.json").read_text())
            agg = []
            for pt in rec["points"]:
                for rows in pt["networks"]:
                    cost, outs, _ = evaluate_rows(list(rows), a0)
                    assert cost == pt["size"]
                    D = max(outs)
                    de = cost - exact[D]
                    db = cost - budget[D]
                    agg.append((de, db))
                    rows_out.append({
                        "profile": name, "variant": tag,
                        "D_rounded": pt["D"], "size": pt["size"],
                        "D_mapped": str(D), "delta_exact": de,
                        "delta_budget": db})
            if agg:
                des = [x[0] for x in agg]
                dbs = [x[1] for x in agg]
                print(f"{name:20s} {tag:8s} n={len(agg):3d}  "
                      f"d_exact[min/max]={min(des)}/{max(des)}  "
                      f"d_budget[min/max]={min(dbs)}/{max(dbs)}  "
                      f"suboptimal={sum(d > 0 for d in des)} "
                      f"budget_viol={sum(d > 0 for d in dbs)}")
    fn = OUT / "map_regret.csv"
    with fn.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    print("rows:", len(rows_out), "->", fn)


if __name__ == "__main__":
    main()
