"""Honest recovery, полный корпус: гибрид проверенных механизмов.

  r=0  -> канонический DP (build_witness_k, k=0, g=0; теорема раздела 1,
          all-trees, без наведения);
  r>=1 -> прямой бюджетный поиск сетей (direct_recovery; полный DFS,
          доказуемо полные отсечения).

Acceptance: независимый replay (валидность, размер == Q,
max(o_b) <= H, max(o_{b+}) == H+1).

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_honest_corpus.py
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
    import time as _t
    from budgeted_dp import check_witness
    n = len(rec["b"])
    chi = rec["chi"] if rec["rounded"] else list(range(n))
    t0 = _t.time()
    out = {"file": rec["file"], "D": rec["D"], "n": n, "r": rec["r"],
           "source": rec["source"], "rounded": rec["rounded"]}
    if rec["r"] == 0:
        import r1_witness_dp as dp
        cb = 0
        for v in chi:
            cb |= 1 << v
        try:
            w = dp.build_witness_k(tuple(rec["b"]), cb, rec["H"], 0, 0, 0)
        except Exception as ex:
            out.update({"status": "ERROR", "error": str(ex)[:200]})
            return out
        out["mechanism"] = "r0_canonical_dp"
        if w is None:
            out["status"] = "NO_WITNESS"
            out["wall_s"] = round(_t.time() - t0, 2)
            return out
        sol = list(w["rows"])
    else:
        from direct_recovery import DirectRecovery
        d = DirectRecovery(tuple(rec["b"]), chi, rec["H"],
                           rec["C"] + rec["r"], max_nodes=500_000)
        sol, status, cnt = d.search()
        out["mechanism"] = "direct_budgeted_search"
        out["counters"] = cnt
        if sol is None:
            out["status"] = status
            out["wall_s"] = round(_t.time() - t0, 2)
            return out
    rep = check_witness(sol, rec)
    out["replay"] = rep
    out["rows"] = [hex(x) for x in sol]
    out["same_as_expected"] = bool(
        [int(h, 16) for h in out["rows"]] ==
        [int(h, 16) for h in rec["expected_rows"]])
    out["status"] = "RECOVERED" if rep["accepted"] \
        else "RECOVERED_BUT_REJECTED"
    out["wall_s"] = round(_t.time() - t0, 2)
    return out


def main():
    inputs = [json.loads(l) for l in open(OUT / "dp_deep_inputs.jsonl")]
    inputs = [r for r in inputs if len(r["b"]) <= 16]  # N=24 отложен
    t0 = time.time()
    res = []
    fh = (OUT / "honest_recovery_rows.jsonl").open("w")
    with Pool(6) as pool:
        for i, out in enumerate(pool.imap_unordered(work, inputs,
                                                    chunksize=2)):
            res.append(out)
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")
            fh.flush()
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(inputs)} ({time.time() - t0:.0f}s)",
                      flush=True)
    fh.close()
    st = Counter(r["status"] for r in res)
    mech = Counter((r.get("mechanism"), r["status"]) for r in res)
    print("statuses:", dict(st))
    print("mechanisms:", dict(mech))
    print("same_as_expected:", sum(1 for r in res
                                   if r.get("same_as_expected")))
    slow = sorted(res, key=lambda r: -r.get("wall_s", 0))[:8]
    for r in slow:
        print("  slow:", r["n"], "r=", r["r"], r["status"],
              r.get("wall_s"), "s", r.get("mechanism"))
    fails = [r for r in res if r["status"] != "RECOVERED"]
    print("fails:", len(fails))
    for r in fails[:10]:
        print("  FAIL:", r["file"], r["D"], r["n"], r["r"], r["status"])
    print(f"elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
