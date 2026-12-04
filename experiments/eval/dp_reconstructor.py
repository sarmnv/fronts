"""Задание №8, этап B/C: конструктор-свидетель и трассы.

Честная маршрутизация (как в db-сборке, src/fronts/build.py):
  - точка решётки зоны равенства -> прямая конструкция equality_zone
    (доказанная, конструктивная, без поиска);
  - остальные -> certified_point (charge LP: budget-first + per-critical
    LP, column generation) — значение сертифицируется LP-сертификатом;
    witness в warm-режиме подаётся как sound seed (upper) и
    перепроверяется replay; в cold-режиме (выборка) свидетель ищет сам
    конвейер (constructors/spectrum/fallback DFS).

Это НЕ единый DP с memoization: статусы и границы — в отчёте
dp_reconstruction_report.md.

CLI:
  python dp_reconstructor.py --input dp_deep_inputs.jsonl \
      --output dp_reconstructed_rows.jsonl --trace dp_lp_traces.jsonl \
      [--cold-every 20] [--cold-timeout 120]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path("/home/work/DSE/fronts")
sys.path.insert(0, str(ROOT / "src"))

from fronts import thresholds as th                      # noqa: E402
from fronts.cellmap.model import evaluate_rows           # noqa: E402
from fronts.charge_lp.exact_front import certified_point  # noqa: E402


def equality_witness(a, D):
    """Свидетель решётки зоны равенства для D, либо None."""
    zone = th.equality_zone(a, with_witnesses=True)
    d_eq = zone["D_eq"]
    for j, w in enumerate(zone["chain"]):
        if d_eq + j == D:
            return tuple(w["rows"]), zone
    return None, zone


def _lower_str(r):
    v = (r.get("lower") or {}).get("value")
    return None if v is None else str(v)


def reconstruct(rec, cold_timeout, do_cold):
    a = tuple(Fraction(x) for x in rec["a"])
    D = Fraction(rec["D"])
    n = len(a)
    seed_rows = tuple(int(h, 16) for h in rec["expected_rows"])
    seed_size = sum(r.bit_count() - 1 for r in seed_rows)
    out = {"file": rec["file"], "D": str(D), "n": n}
    t0 = time.time()
    rows, zone = equality_witness(a, D)
    if rows is not None:
        cost, outputs, _ = evaluate_rows(list(rows), a)
        out.update({"route": "equality_lattice", "value": cost,
                    "rows": [hex(x) for x in rows],
                    "status": "snir_identity+replay",
                    "witness_origin": "equality_construction",
                    "certified": bool(cost == seed_size
                                      and max(outputs) == D),
                    "diagnostics": {"n_lp": 0, "n_replay": 1}})
    else:
        r = certified_point(a, D, upper=(seed_size, seed_rows),
                            use_fallback=False, timeout_s=cold_timeout)
        out.update({"route": "charge_lp",
                    "value": r.get("cost"),
                    "rows": ([hex(x) for x in r["rows"]]
                             if r.get("rows") else None),
                    "status": r["status"],
                    "witness_origin": "seed_recertified",
                    "certified": bool(r["status"] in
                                      ("certified_without_critical",
                                       "certified_without_search")),
                    "diagnostics": {"n_lp": r.get("n_lp"),
                                    "n_replay": r.get("n_replay"),
                                    "lower": _lower_str(r)}})
    out["wall_s"] = round(time.time() - t0, 2)
    out["same_as_expected"] = bool(
        out["rows"] is not None and
        [int(h, 16) for h in out["rows"]] == list(seed_rows))
    # холодная реконструкция (без seed) для выборки
    if do_cold and out["route"] == "charge_lp":
        t0 = time.time()
        r = certified_point(a, D, use_fallback=True,
                            timeout_s=cold_timeout)
        out["cold"] = {"status": r["status"], "cost": r.get("cost"),
                       "has_witness": r.get("rows") is not None,
                       "n_lp": r.get("n_lp"),
                       "wall_s": round(time.time() - t0, 2),
                       "reconstructed": bool(
                           r.get("cost") == seed_size
                           and r.get("rows") is not None)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--cold-every", type=int, default=20)
    ap.add_argument("--cold-timeout", type=int, default=120)
    ap.add_argument("--cold-fallback-all", action="store_true",
                    default=True)
    args = ap.parse_args()
    inputs = [json.loads(l) for l in open(args.input)]
    n_oracle = 0
    with open(args.output, "w") as fo, open(args.trace, "w") as ft:
        for i, rec in enumerate(inputs):
            is_fb = rec["source"] == "fallback"
            do_cold = (n_oracle % args.cold_every == 0) or \
                (is_fb and len(rec["a"]) <= 10)
            out = reconstruct(rec, args.cold_timeout, do_cold)
            if out["route"] == "charge_lp":
                n_oracle += 1
            fo.write(json.dumps(out) + "\n")
            if rec["source"] in ("lp_certified", "fallback"):
                ft.write(json.dumps({
                    "file": out["file"], "D": out["D"],
                    "route": out["route"], "status": out["status"],
                    "value": out["value"],
                    "witness_origin": out.get("witness_origin"),
                    "diagnostics": out.get("diagnostics"),
                    "wall_s": out["wall_s"],
                    "cold": out.get("cold")}) + "\n")
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(inputs)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
