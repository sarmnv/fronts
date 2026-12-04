"""Этап G.5: корпусный прогон budgeted recovery по всем 1104 входам.

Режим oracle_budget: Q = C + r из dp_deep_inputs.jsonl; дерево T —
последнее дерево expected-свидетеля (tree_guided: уровень дерева
направлен, уровень augmentation — честный поиск с безопасными
отсечениями).  Acceptance — независимый replay (валидность, размер
ровно Q, max(o_b) <= H, max(o_{b+}) == H+1); совпадение rows не
требуется.

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_budgeted_corpus.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

ROOT = Path("/home/work/DSE/fronts")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments/eval"))

OUT = ROOT / "experiments/eval/intermediate_pilot"


def work(rec):
    from budgeted_dp import BudgetedRecovery, check_witness
    from dr_promotion_unitorder import tree_from_rows
    n = len(rec["b"])
    chi = rec["chi"] if rec["rounded"] else list(range(n))
    rows_exp = tuple(int(h, 16) for h in rec["expected_rows"])
    try:
        t_T = tree_from_rows(rows_exp, n)
        br = BudgetedRecovery(tuple(rec["b"]), chi, rec["H"],
                              rec["C"] + rec["r"], t_T,
                              max_nodes=2_000_000)
        t0 = time.time()
        sol, status, cnt = br.search()
        el = time.time() - t0
    except Exception as ex:
        return {"file": rec["file"], "D": rec["D"], "n": n,
                "r": rec["r"], "source": rec["source"],
                "status": "ERROR", "error": str(ex)[:200]}
    out = {"file": rec["file"], "D": rec["D"], "n": n, "r": rec["r"],
           "source": rec["source"], "rounded": rec["rounded"],
           "budget": br.budget, "B_T": br.B_T,
           "n_free": sum(len(f) for f in br.free),
           "status": status, "counters": cnt,
           "wall_s": round(el, 3), "tree_guided": True}
    if sol is not None:
        rep = check_witness(sol, rec)
        out["replay"] = rep
        out["same_as_expected"] = bool(tuple(sol) == rows_exp)
        if not rep["accepted"]:
            out["status"] = "RECOVERED_BUT_REJECTED"
        out["rows"] = [hex(x) for x in sol]
    return out


def main():
    inputs = [json.loads(l) for l in open(OUT / "dp_deep_inputs.jsonl")]
    t0 = time.time()
    res = []
    with Pool(5) as pool:
        for i, out in enumerate(pool.imap_unordered(work, inputs,
                                                    chunksize=8)):
            res.append(out)
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(inputs)} ({time.time() - t0:.0f}s)",
                      flush=True)
    with (OUT / "budgeted_dp_rows.jsonl").open("w") as fh:
        for r in sorted(res, key=lambda r: (r["file"], r["D"])):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (OUT / "budgeted_dp_traces.jsonl").open("w") as fh:
        for r in sorted(res, key=lambda r: (r["file"], r["D"])):
            fh.write(json.dumps({"file": r["file"], "D": r["D"],
                                 "status": r["status"],
                                 "budget": r.get("budget"),
                                 "n_free": r.get("n_free"),
                                 "counters": r.get("counters"),
                                 "wall_s": r.get("wall_s")},
                                ensure_ascii=False) + "\n")
    fails = [r for r in res if r["status"] != "RECOVERED"]
    with (OUT / "budgeted_dp_failures.jsonl").open("w") as fh:
        for r in sorted(fails, key=lambda r: (r["file"], r["D"])):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    st = Counter(r["status"] for r in res)
    print("statuses:", dict(st))
    print("same_as_expected:", sum(1 for r in res
                                   if r.get("same_as_expected")))
    print("accepted:", sum(1 for r in res
                           if (r.get("replay") or {}).get("accepted")))
    big = sorted(res, key=lambda r: -r.get("wall_s", 0))[:8]
    for r in big:
        print(" slow:", r["n"], "r=", r["r"], r["status"],
              r.get("wall_s"), "nodes", (r.get("counters") or {}).get("nodes"))
    print(f"elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
