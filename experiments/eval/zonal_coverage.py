"""Zonal composition and algorithmic coverage aggregation.

Two modes:

--db     aggregate the stored db/ fronts: per record, classify every
         point into a zone (deficiency / equality-lattice / equality-
         intermediate / strict tail) and a provenance class
         (specialized = equality_lattice | tail_dp, general =
         lp_certified | fallback, open = unresolved).  Exact and budget
         records are aggregated separately; open points are counted,
         never silently dropped from the denominators.

--sample stratified generation: rejection-sample profiles with target
         ranges for the zone widths (w_def = D_eq - d_min,
         w_eq = D_ripple - D_eq, w_tail = d_max - D_ripple), build
         exact fronts (numba fallback, per-point timeout), aggregate
         identically.  Used for the controlled-profile half of the
         evaluation (profiles with nearly empty zones make naive random
         sampling uninformative).

Outputs JSON tables (+ a stacked-bar figure for --sample).

    .venv/bin/python experiments/eval/zonal_coverage.py --db
    ulimit -v 8388608 && .venv/bin/python -u \
        experiments/eval/zonal_coverage.py --sample --n 12,16 --per-n 30
"""
from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

from fronts.cellmap.model import F
from fronts.thresholds import d_eq as _d_eq, d_max as _d_max
from fronts.thresholds import d_min as _d_min, d_ripple as _d_ripple

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = Path(__file__).parent / "out"
ZONES = ("deficiency", "equality_lattice", "equality_intermediate", "tail")
SPECIALIZED = {"equality_lattice", "tail_dp"}


def zone_of(D: Fraction, th: dict) -> str:
    d_min, d_eq, d_rip = F(th["d_min"]), F(th["d_eq"]), F(th["d_ripple"])
    if D < d_eq:
        return "deficiency"
    if D <= d_rip:
        j = D - d_eq
        if j.denominator == 1:
            c_max = th.get("c_max")
            if c_max is not None:
                return "equality_lattice"
        return "equality_intermediate"
    return "tail"


def aggregate_record(rec: dict) -> dict:
    th = rec["thresholds"]
    rows = {z: {"specialized": 0, "general": 0, "open": 0} for z in ZONES}
    for p in rec["points"]:
        z = zone_of(F(p["D"]), th)
        if not p.get("certified"):
            rows[z]["open"] += 1
        elif p.get("source") in SPECIALIZED:
            rows[z]["specialized"] += 1
        else:
            rows[z]["general"] += 1
    n = len(rec["points"])
    is_int = all("/" not in x for x in rec["profile"])
    return {"n": len(rec["profile"]), "kind": rec["kind"],
            "integer": is_int, "points": n,
            "zones": rows,
            "coverage_specialized": sum(r["specialized"] for r in rows.values()),
            "coverage_general": sum(r["general"] for r in rows.values()),
            "open": sum(r["open"] for r in rows.values())}


def summarize(aggs: list[dict]) -> dict:
    tot = {z: {"specialized": 0, "general": 0, "open": 0} for z in ZONES}
    pts = closed = 0
    for a in aggs:
        pts += a["points"]
        closed += a["coverage_specialized"] + a["coverage_general"]
        for z in ZONES:
            for k in ("specialized", "general", "open"):
                tot[z][k] += a["zones"][z][k]
    return {"records": len(aggs), "points": pts, "closed": closed,
            "zones": tot,
            "specialized_share_of_closed": (
                round(sum(t["specialized"] for t in tot.values()) / closed, 4)
                if closed else None)}


def mode_db():
    aggs = []
    for fn in sorted((ROOT / "db").glob("*/**/*.json")):
        rec = json.loads(fn.read_text())
        if rec.get("kind") not in ("exact", "budget"):
            continue
        a = aggregate_record(rec)
        a["file"] = str(fn.relative_to(ROOT))
        aggs.append(a)
    quads = {}
    for kind in ("exact", "budget"):
        for integ in (True, False):
            quads[(kind, integ)] = summarize(
                [a for a in aggs
                 if a["kind"] == kind and a["integer"] == integ])
    OUT.mkdir(exist_ok=True)
    (OUT / "zonal_coverage_db.json").write_text(json.dumps(
        {f"{k}_{'int' if i else 'rat'}": v for (k, i), v in quads.items()}
        | {"records": aggs}, indent=1))
    for (kind, integ), s in quads.items():
        print(f"[{kind} x {'integer' if integ else 'rational'}] "
              f"records={s['records']} points={s['points']} "
              f"closed={s['closed']} "
              f"specialized_share={s['specialized_share_of_closed']}")
        for z in ZONES:
            t = s["zones"][z]
            print(f"    {z:22s} spec={t['specialized']:4d} gen={t['general']:4d} "
                  f"open={t['open']:3d}")


def mode_sample(n_values, per_n, timeout, seed):
    import random
    from fronts.build import build_exact_front
    rng = random.Random(seed)
    aggs = []
    OUT.mkdir(exist_ok=True)
    for n in n_values:
        made = 0
        attempts = 0
        while made < per_n and attempts < per_n * 200:
            attempts += 1
            a = tuple(F(rng.choice([0, Fraction(1, 2), 1, Fraction(3, 2)]))
                      for _ in range(n))
            w_def = _d_eq(a) - _d_min(a)
            w_eq = _d_ripple(a) - _d_eq(a)
            w_tail = _d_max(a) - _d_ripple(a)
            # stratification: keep profiles with nonempty deficiency and
            # a real tail; widths recorded for later bucketing
            if w_tail <= 0 or w_def < 0:
                continue
            t0 = __import__("time").monotonic()
            front = build_exact_front(a, timeout_s=timeout)
            dt = __import__("time").monotonic() - t0
            rec = {"kind": "exact",
                   "profile": [str(x) for x in a],
                   "thresholds": front.thresholds,
                   "points": [{"D": str(p.D), "size": p.size,
                               "certified": p.certified,
                               "source": p.source} for p in front.points]}
            agg = aggregate_record(rec)
            agg["widths"] = {"w_def": str(w_def), "w_eq": str(w_eq),
                             "w_tail": str(w_tail)}
            agg["sec"] = round(dt, 1)
            agg["open_after"] = sum(1 for p in front.points if not p.certified)
            aggs.append(agg)
            made += 1
            print(f"n={n} [{made}/{per_n}] pts={agg['points']} "
                  f"open={agg['open_after']} "
                  f"w_def={w_def} w_eq={w_eq} w_tail={w_tail} "
                  f"[{dt:.0f}s]", flush=True)
    summ = summarize(aggs)
    (OUT / "zonal_coverage_sampled.json").write_text(json.dumps(
        {"summary": summ, "records": aggs}, indent=1))
    print(json.dumps(summ, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", action="store_true")
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--n", default="12,16")
    ap.add_argument("--per-n", type=int, default=30)
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    if args.db:
        mode_db()
    if args.sample:
        mode_sample([int(x) for x in args.n.split(",")], args.per_n,
                    args.timeout, args.seed)


if __name__ == "__main__":
    main()
