"""Проверка структурного ориентира extraction (теоретик, 2026-12-03).

Утверждение: для всех 525 записей (alpha,beta)=(0,1) существует цепочка
    U --L, без листа 0--> S (zero-defect: B_S=C, E_S=H)
      --R, с листом 0--> W (tagged packed-минимизатор, p_H = C+1);
для всех 180 записей (1,0) достаточно одного containing-0 left-вращения
U -> W (tagged tight, p_H(W) <= pi_T).

Корпус: dr_locked_tight_promotion.jsonl (705 записей 6.1/7.1).
Проверка существования — полным перебором вращений, без использования
сохранённых свидетелей; совпадение с записанным W фиксируется отдельно.

Run: .venv/bin/python -u experiments/eval/dr_pivot_check.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")

import dr_core as dr
from dr_some_min_atlas import labeled_str, labeled_depths
from dr_rotutil import rotations_pos
from dr_locked_shared_scan import e_prefix
from dr_promotion_unitorder import tree_from_rows
from dr_witness_deep_analysis import rec_of, w_met

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")


def main():
    t0 = time.time()
    recs = [json.loads(l) for l in
            open(OUT / "dr_locked_tight_promotion.jsonl")]
    cache = {}
    stats = Counter()
    fails = []
    out_recs = []
    for r in recs:
        b = tuple(r["b"])
        H, v, C, q_v = r["H"], r["v"], r["C"], r["q_v"]
        n = len(b)
        e = e_prefix(b)
        t_T = tree_from_rows(tuple(int(h, 16) for h in r["T"]["rows"]), n)
        t_U = tree_from_rows(tuple(int(h, 16) for h in r["U"]["rows"]), n)
        _, mU = w_met(t_U, b, H, e, cache)
        _, mT = w_met(t_T, b, H, e, cache)
        beta = r["beta"]
        rec = {"b": list(b), "H": H, "v": v, "C": C, "q_v": q_v,
               "alpha": r["alpha"], "beta": beta}
        if beta == 1:
            # искомая цепочка U -L(без 0)-> S(zd) -R(с 0)-> W
            chains = []
            for S, pos1, drc1, span1 in rotations_pos(t_U):
                if drc1 != "L" or span1[0] == 0:
                    continue
                recS = rec_of(S, n, cache)
                o_S = dr.eval_int(recS.rows, b)[1]
                if not (recS.B == C and max(o_S) == H):
                    continue
                # S zero-defect; ищем R-вращение с листом 0 в W
                for W, pos2, drc2, span2 in rotations_pos(S):
                    if drc2 != "R" or span2[0] != 0:
                        continue
                    _, mW = w_met(W, b, H, e, cache)
                    if not (mW["D"] == H
                            and b[v] + mW["depths"][v] == H
                            and mW["tight"] and mW["p_H"] == q_v):
                        continue
                    chains.append({
                        "S": {"tree": labeled_str(S),
                              "rows": [hex(x) for x in recS.rows],
                              "outputs": list(o_S), "B": recS.B},
                        "rot1": {"pos": list(pos1), "dir": drc1,
                                 "span": list(span1)},
                        "rot2": {"pos": list(pos2), "dir": drc2,
                                 "span": list(span2)},
                        "W": {"tree": labeled_str(W), "K": mW["K"],
                              "R": mW["R"], "p_H": mW["p_H"]}})
            rec["n_chains"] = len(chains)
            if chains:
                stats["beta1_chain"] += 1
                # совпадение с записанным двухшаговым свидетелем
                w_rec = r.get("witness2", {}).get("W", {}).get("tree")
                rec["matches_witness2"] = any(
                    c["W"]["tree"] == w_rec for c in chains)
                if rec["matches_witness2"]:
                    stats["beta1_matches_witness2"] += 1
                rec["chain"] = chains[0]
            else:
                stats["BETA1_NO_CHAIN"] += 1
                fails.append(rec)
        else:
            # (1,0): одно containing-0 L-вращение U -> W
            goods = []
            for W, pos, drc, span in rotations_pos(t_U):
                if drc != "L" or span[0] != 0:
                    continue
                _, mW = w_met(W, b, H, e, cache)
                if not (mW["D"] == H and b[v] + mW["depths"][v] == H
                        and mW["tight"] and mW["p_H"] <= mT["pi"]):
                    continue
                goods.append({"pos": list(pos), "span": list(span),
                              "tree": labeled_str(W), "W": mW})
            rec["n_one_step"] = len(goods)
            rec["D_U"] = mU["D"]
            if goods:
                stats["beta0_one_step"] += 1
                rec["witness"] = goods[0]
                if mU["D"] != H:
                    stats["beta0_one_step_despite_DU"] += 1
            else:
                stats["BETA0_NO_STEP"] += 1
                fails.append(rec)
        out_recs.append(rec)
    with (OUT / "dr_pivot_check.jsonl").open("w") as fh:
        for rec in out_recs:
            fh.write(json.dumps(rec) + "\n")
    print(f"stats: {dict(stats)}")
    print(f"fails: {len(fails)}")
    for f in fails[:5]:
        print(" FAIL:", f["b"], f["H"], f["v"], f["alpha"], f["beta"])
    print(f"elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
