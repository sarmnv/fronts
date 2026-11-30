"""Задание (10) §3.12: полный зональный перебор N=7, b in {0,1,2}.

Для каждой конфигурации (b, chi, H): оптимальные tagged exact-сети;
для оптимумов с gap=0 (последний выход уровня H) и tagged-последним
выходом: B_T, k=cells-B_T, K=E_T-H, знак K-k. Зональность =
(min untagged размер при задержке <= H) == C.

Искомый контрпример к (E0): ЗОНАЛЬНАЯ конфигурация с K > k.

Для одноячеечных K>=2 проверяется ценовое uncrossing (P1): preserve-all
семейство (содержит W=[y,x] и все непересекающиеся с W вершины T)
содержит дерево с последним выходом (H,True) и ценой
p_H(S)=B_S+max(E_S-H,0) <= B_T+1. Любой FAIL сохраняется полностью.

Оптимизация: один mask-replay на (b, M); для chi-петли предвычисляются
(cost, max_level, MH, last) -- сеть квалифицируется при max_level==H и
MH & chi != 0 (глобальный tagged (H,1)); минимум по стоимости и
tagged-последний выход -- побитово.

Output: experiments/eval/intermediate_pilot/e0_n7_scan.jsonl
Run:  ulimit -v 8388608 && .venv/bin/python -u experiments/eval/e0_n7_scan.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")

from fronts.cellmap import all_networks
from fronts.cellmap.model import evaluate_rows
from fronts.thresholds import equality_zone
from check_lemma_L import last_tree_cells, cells_of
from tree_hypothesis import gen_trees
from lift_search import cells_of_tree
import r1_witness_dp as dp
import r1_bruteforce as bf

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")
TREES7 = gen_trees(0, 6)


def crossing(iv, W):
    lo = max(iv[0], W[0])
    hi = min(iv[1], W[1])
    if lo > hi:
        return False
    inside = iv[0] >= W[0] and iv[1] <= W[1]
    covers = W[0] >= iv[0] and W[1] <= iv[1]
    return not (inside or covers)


def main():
    n = 7
    t0 = time.time()
    nets = all_networks(n)
    stats = defaultdict(int)
    viol = []
    profs = 0
    for b in product((0, 1, 2), repeat=n):
        b = tuple(int(v) for v in b)
        f = int(equality_zone(tuple(Fraction(v) for v in b),
                              with_witnesses=False)["f"])
        h_lo = max(b) + 1
        h_hi = f - (n - 1)
        if h_lo > h_hi:
            continue
        profs += 1
        # (cost, max_level, MH, last(level,mask), rows)
        pre = []
        for rows in nets:
            cost = sum(r.bit_count() - 1 for r in rows)
            pairs = bf.tagged_replay_masks(rows, b)
            ml = max(p[0] for p in pairs)
            mh = 0
            for lv, mk in pairs:
                if lv == ml:
                    mh |= mk
            pre.append((cost, ml, mh, pairs[-1], rows))
        for H in range(h_lo, h_hi + 1):
            C = f - H
            s_un = None
            for cost, ml, mh, last, rows in pre:
                if ml <= H and (s_un is None or cost < s_un):
                    s_un = cost
            zonal = (s_un == C)
            for chi_bits in range(1 << n):
                s_tag = None
                opt = []
                for cost, ml, mh, last, rows in pre:
                    if ml != H or not (mh & chi_bits):
                        continue
                    lv, mk = last
                    lt = (lv, 1 if (mk & chi_bits) else 0)
                    if s_tag is None or cost < s_tag:
                        s_tag = cost
                        opt = [(cost, rows, lt)]
                    elif cost == s_tag:
                        opt.append((cost, rows, lt))
                if s_tag is None or s_tag <= C:
                    continue
                for cost, rows, lt in opt:
                    if lt != (H, 1):
                        continue
                    tc = last_tree_cells(cells_of(rows), n)
                    rowsT = dp.canonical_rows(set(tc), n)
                    bT = sum(r.bit_count() - 1 for r in rowsT)
                    k = cost - bT
                    eT = max(evaluate_rows(list(rowsT), b)[1])
                    kk = (eT - H) - k
                    key = "zonal" if zonal else "nonzonal"
                    stats[(key, "K>k" if kk > 0 else "K=k")] += 1
                    if zonal and kk > 0:
                        viol.append({
                            "E0": True, "b": list(b),
                            "chi_bits": chi_bits, "H": H, "C": C,
                            "size": cost, "B_T": bT, "k": k, "K": eT - H,
                            "rows_hex": [hex(r) for r in rows]})
                    # (P1) для одноячеечных K>=2
                    if k == 1 and eT - H >= 2:
                        extra = [(x, y) for x in range(n)
                                 for y in range(1, x)
                                 if (rows[x] >> y) & 1
                                 and not (rowsT[x] >> y) & 1]
                        if len(extra) == 1:
                            (xc, yc) = extra[0]
                            zc = next((s for s in range(yc + 1, xc + 1)
                                       if (rowsT[xc] >> s) & 1), xc)
                            Wc = (yc, xc)
                            needc = {iv for iv in tc
                                     if not crossing(iv, Wc)} | {Wc}
                            chi_set = {v for v in range(n)
                                       if (chi_bits >> v) & 1}
                            p1_ok = False
                            family = []
                            for tt in TREES7:
                                cs = set()
                                cells_of_tree(tt, 0, n - 1, cs)
                                if not needc <= cs:
                                    continue
                                if any(crossing(iv, Wc) for iv in cs):
                                    continue
                                rS = dp.canonical_rows(cs, n)
                                tgS, _ = dp.tagged_replay(rS, b, chi_set)
                                eS = max(evaluate_rows(list(rS), b)[1])
                                bS = sum(r.bit_count() - 1
                                         for r in rS)
                                family.append((tuple(rS), eS, bS))
                                if (tgS and tgS[-1] == (H, 1)
                                        and bS + max(eS - H, 0)
                                        <= bT + 1):
                                    p1_ok = True
                            stats[("P1", "ok" if p1_ok else "FAIL")] += 1
                            if not p1_ok:
                                viol.append({
                                    "P1_FAIL": True, "b": list(b),
                                    "chi_bits": chi_bits, "H": H,
                                    "rows_hex": [hex(r) for r in rows],
                                    "cell": [xc, yc],
                                    "family": family})
        if profs % 100 == 0:
            print(f"[{profs}] {time.time()-t0:.0f}s "
                  f"stats={dict(stats)} viol={len(viol)}", flush=True)
    with open(OUT / "e0_n7_scan.jsonl", "w") as fh:
        for v in viol:
            fh.write(json.dumps(v, ensure_ascii=False) + "\n")
    print(f"\nИТОГ {time.time()-t0:.0f}s: profiles={profs} "
          f"stats={dict(stats)} нарушений: {len(viol)}")


if __name__ == "__main__":
    main()
