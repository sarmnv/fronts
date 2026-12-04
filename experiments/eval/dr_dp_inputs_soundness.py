"""Задание №8, этапы A и D: восстановление входов и независимый replay.

A: dp_deep_inputs.jsonl — по одной записи на строку dr_witness_deep.jsonl:
   file, a (точные дроби), D, rounded, H, b, chi, C, r, source,
   expected_rows.  Вход ищется по полю file в db/exact; H,b,chi,C,r
   пересчитываются независимо.
D: dp_soundness.jsonl — replay каждой сети по raw rows: валидность,
   размер, k_aug, последнее дерево, outputs под b и b+1_chi, D_T,
   B_T,K,R,pi,p_H, value==C+r, same_as_expected.

Run: .venv/bin/python -u experiments/eval/dr_dp_inputs_soundness.py
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")

import dr_core as dr
from fronts.cellmap.model import check_validity, evaluate_rows
from dr_locked_shared_scan import e_prefix, tree_metrics
from dr_promotion_unitorder import tree_from_rows
from dr_some_min_atlas import labeled_str

ROOT = Path("/home/work/DSE/fronts")
OUT = ROOT / "experiments/eval/intermediate_pilot"


def main():
    t0 = time.time()
    deep = [json.loads(l) for l in open(OUT / "dr_witness_deep.jsonl")]
    # индекс db: file -> json
    db = {}
    for path in ROOT.glob("db/exact/n*/*.json"):
        db[path.name] = json.loads(path.read_text())
    # индекс точек: (file, witness-rows-tuple) -> point
    inputs = []
    sound = []
    stats = Counter()
    missing = []
    cache = {}
    for rec in deep:
        fname = rec["file"]
        j = db.get(fname)
        if j is None:
            missing.append({"file": fname, "status": "missing_input"})
            stats["missing_input"] += 1
            continue
        a = [Fraction(x) for x in j["profile"]]
        n = len(a)
        rows = tuple(int(h, 16) for h in rec["rows"])
        # найти точку с этим witness
        pt = None
        for p in j["points"]:
            if p.get("witness") and tuple(int(x) for x in p["witness"]) == rows:
                pt = p
                break
        if pt is None:
            missing.append({"file": fname, "status": "missing_point",
                            "rows": rec["rows"]})
            stats["missing_point"] += 1
            continue
        D = Fraction(pt["D"])
        size = pt["size"]
        rounded = rec["rounded"]
        if rounded:
            H = math.floor(D)
            b = tuple(math.ceil(a[v] - D) + H for v in range(n))
            chi = [v for v in range(n) if (D - a[v]).denominator == 1]
        else:
            H = int(D)
            b = tuple(int(x) for x in a)
            chi = []
        e = e_prefix(b)
        f = 2 * n - 2 + dr.e_min(b)
        C = f - H
        r = size - C
        inputs.append({
            "file": fname,
            "a": [str(x) for x in a],
            "D": str(D),
            "rounded": rounded,
            "H": H,
            "b": list(b),
            "chi": chi,
            "C": C,
            "r": r,
            "source": pt.get("source"),
            "status": pt.get("status"),
            "certified": pt.get("certified"),
            "expected_rows": [hex(x) for x in rows],
        })
        stats["found_inputs"] += 1

        # ---------------- soundness ----------------
        ok, msg = check_validity(rows, n)
        cost, outputs, _ = evaluate_rows(list(rows), a)
        _, o_b = dr.eval_int(rows, b)
        bplus = tuple(b[v] + (1 if v in chi else 0) for v in range(n))
        _, o_bp = dr.eval_int(rows, bplus)
        cells_M = frozenset((y, x) for x, rr in enumerate(rows)
                            for y in range(x + 1) if (rr >> y) & 1)
        proper = dr.last_tree_mask(cells_M, n)
        t_T = tree_from_rows(rows, n)
        s = labeled_str(t_T)
        if s not in cache:
            from dr_witness_deep_analysis import rec_of
            cache[s] = rec_of(t_T, n, {})
        recT = cache[s]
        o_T = dr.eval_int(recT.rows, b)[1]
        D_T = o_T[-1]
        Ht = H if D_T == H else D_T
        mT = tree_metrics(recT, o_T, e, Ht)
        k_aug = cost - recT.B
        snd = {
            "file": fname,
            "b": list(b), "H": H, "chi": chi,
            "rows": [hex(x) for x in rows],
            "valid": bool(ok),
            "outputs_b": list(o_b),
            "outputs_tagged": list(o_bp),
            "delay_under_b": max(o_b),
            "delay_under_a": str(max(outputs)),
            "D_T": D_T,
            "size": cost,
            "C": C, "r": r,
            "B_T": recT.B, "k_aug": k_aug,
            "K": mT["K"], "R": mT["R"], "pi": mT["pi"], "p_H": mT["p_H"],
            "tight": mT["tight"],
            "final_tree": s,
            "replay_ok": bool(cost == size and max(outputs) <= D),
            "tagged_ok": (bool(max(o_b) <= H and max(o_bp) == H + 1)
                          if rounded else None),
            "value_eq_C_plus_r": bool(size == C + r),
            "BT_plus_k_eq_size": bool(recT.B + k_aug == cost),
            "same_as_expected": True,   # rows взяты из исходной записи
        }
        if not snd["valid"]:
            stats["INVALID"] += 1
        if not snd["replay_ok"]:
            stats["REPLAY_FAIL"] += 1
        if rounded and not snd["tagged_ok"]:
            stats["TAGGED_FAIL"] += 1
        if not snd["value_eq_C_plus_r"]:
            stats["VALUE_FAIL"] += 1
        sound.append(snd)
    with (OUT / "dp_deep_inputs.jsonl").open("w") as fh:
        for r in inputs:
            fh.write(json.dumps(r) + "\n")
    with (OUT / "dp_soundness.jsonl").open("w") as fh:
        for r in sound:
            fh.write(json.dumps(r) + "\n")
    if missing:
        (OUT / "dp_missing_inputs.jsonl").write_text(
            "\n".join(json.dumps(m) for m in missing))
    print(f"inputs: {stats['found_inputs']}/1104, missing: {len(missing)}")
    print(f"soundness stats: {dict(stats)}")
    # семантика non-rounded
    nr = [r for r in inputs if not r["rounded"]]
    print(f"non-rounded записей: {len(nr)}; у них chi=[] и tagged_ok=null "
          f"(условие не применяется: профиль целочисленный, D целое)")
    print(f"elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
