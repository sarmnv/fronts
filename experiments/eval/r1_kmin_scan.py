"""Задание §3.5: brute-force k_min и дифференциальная сверка k<=2.

Для каждой конфигурации (b, chi, H) с s_tag = C+r (оптимальный tagged
exact-размер) перебираются ВСЕ оптимальные сети; для каждой:
  k = |M \\ M_{T(M)}|,  gap = H - D_T(b),  slack = r - gap,
  B_T, row-профиль X (мультимножество длин цепочек по строкам).

Сводка: гистограмма (n, r, k_min); для минимальных оптимумов row-профиль;
главный искомый контрпример k_min >= 3 (полный пакет: b, chi, H, C, r,
все оптимумы rows, last trees, X); примеры с большим slack при k<=2.

Оптимизация: на (b, M) один mask-replay; для chi-петли предвычисляются
(cost, max_level, MH, last_pair); сеть квалифицируется для chi при
max_level == H и MH & chi != 0.

Output: experiments/eval/intermediate_pilot/r1_kmin_scan.jsonl (к-мы >= 3
и сводки)
Run:  ulimit -v 8388608 && .venv/bin/python -u experiments/eval/r1_kmin_scan.py [n values...]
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
from fronts.thresholds import equality_zone
from check_lemma_L import last_tree_cells, cells_of
import r1_bruteforce as bf
import r1_witness_dp as dp

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")

NETS = {}


def nets(n):
    if n not in NETS:
        NETS[n] = all_networks(n)
    return NETS[n]


def scan_space(n, values, tag, fh, t0, hist, k3_cases, bigslack):
    for b in product(values, repeat=n):
        b = tuple(int(v) for v in b)
        f = int(equality_zone(tuple(Fraction(v) for v in b),
                              with_witnesses=False)["f"])
        h_lo = max(b) + 1
        h_hi = f - (n - 1)
        if h_lo > h_hi:
            continue
        # (cost, max_level, MH, last(level,mask)) на (b, M)
        pre = []
        for rows in nets(n):
            cost = sum(r.bit_count() - 1 for r in rows)
            pairs = bf.tagged_replay_masks(rows, b)
            lvl = [p[0] for p in pairs]
            ml = max(lvl)
            mh = 0
            for lv, mk in pairs:
                if lv == ml:
                    mh |= mk
            pre.append((cost, ml, mh, pairs[-1], rows))
        for H in range(h_lo, h_hi + 1):
            C = f - H
            for chi_bits in range(1 << n):
                s_tag = None
                opt = []
                for cost, ml, mh, last, rows in pre:
                    if ml != H or not (mh & chi_bits):
                        continue
                    if s_tag is None or cost < s_tag:
                        s_tag = cost
                        opt = [rows]
                    elif cost == s_tag:
                        opt.append(rows)
                if s_tag is None or s_tag < C + 1:
                    continue
                r = s_tag - C
                # per-optimum k, gap, slack, row-profile
                kmin = 99
                min_rows_prof = None
                for rows in opt:
                    tc = last_tree_cells(cells_of(rows), n)
                    rowsT = dp.canonical_rows(set(tc), n)
                    ex_cells = [(x, u) for x in range(n)
                                for u in range(1, x)
                                if (rows[x] >> u) & 1
                                and not (rowsT[x] >> u) & 1]
                    k = len(ex_cells)
                    _, outsT, _ = bf.evaluate_rows(list(rowsT), b)
                    gap = H - outsT[n - 1]
                    slack = r - gap
                    hist[(n, r, k)] += 1
                    if k < kmin:
                        kmin = k
                        from collections import Counter as _C
                        prof = tuple(sorted(_C(x for x, _ in
                                               ex_cells).values()))
                        min_rows_prof = prof
                    if slack >= 2 and k <= 2 and len(bigslack) < 100:
                        bigslack.append({
                            "space": tag, "b": list(b), "chi_bits": chi_bits,
                            "H": H, "C": C, "r": r, "k": k, "gap": gap,
                            "slack": slack,
                            "rows_hex": [hex(x) for x in rows]})
                hist[("kmin", n, r, kmin)] += 1
                if kmin >= 3:
                    k3_cases.append({
                        "space": tag, "b": list(b),
                        "chi": [int((chi_bits >> v) & 1)
                                for v in range(n)],
                        "H": H, "C": C, "r": r, "k_min": kmin,
                        "row_profile_min": min_rows_prof,
                        "optimizers": [{
                            "rows_hex": [hex(x) for x in rows],
                            "last_tree": sorted(last_tree_cells(
                                cells_of(rows), n)),
                        } for rows in opt]})
                    fh.write(json.dumps(k3_cases[-1], ensure_ascii=False)
                             + "\n")
                    fh.flush()
        print(f"[{tag}] b={b} ({time.time()-t0:.0f}s) "
              f"k3={len(k3_cases)}", flush=True)


def main():
    t0 = time.time()
    spaces = [(5, (0, 1, 2), "N5_012"), (6, (0, 1, 2), "N6_012"),
              (6, (0, 1), "N6_01"), (7, (0, 1), "N7_01")]
    if len(sys.argv) > 1:
        want = set(sys.argv[1:])
        spaces = [s for s in spaces if s[2] in want]
    fh = open(OUT / "r1_kmin_scan.jsonl", "a")
    hist = defaultdict(int)
    k3 = []
    bigslack = []
    for n, values, tag in spaces:
        scan_space(n, values, tag, fh, t0, hist, k3, bigslack)
        out = {
            "space": tag, "hist": {str(k): v for k, v in
                                   sorted(hist.items(),
                                          key=lambda kv: str(kv[0]))},
            "k3_count": len(k3), "bigslack_count": len(bigslack),
            "wall_s": int(time.time() - t0),
        }
        (OUT / f"r1_kmin_summary_{tag}.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1))
        print(json.dumps(out, ensure_ascii=False)[:400], flush=True)
    fh.close()
    json.dump(bigslack, open(OUT / "r1_bigslack_k2.json", "w"),
              ensure_ascii=False)
    print(f"ИТОГ {time.time()-t0:.0f}s: k_min>=3 случаев: {len(k3)}; "
          f"bigslack k<=2 примеров: {len(bigslack)}")


if __name__ == "__main__":
    main()
