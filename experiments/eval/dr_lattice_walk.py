"""Ходьба по решётке задержки: k-удаления и обмены между соседними
точками точного фронта.

Для каждой соседней пары (D1 < D2) точек с witness ищется ход:
  ds = s1 - s2 > 0:  k-удаление k=ds из w1 -> валидная сеть, задержка
                     ровно D2, размер s2;
  ds == 0:           одна замена, затем двойная (bounded);
  ds < 0:            обратное k-удаление из w2 -> задержка D1;
  fallback:          смешанный обмен (remove k+1, add 1) при |ds|<=2.
Каждый найденный ход — сертификат: список ячеек, итоговые rows,
независимый replay (validity, delay == цель, size == цель),
совпадение с хранимым свидетелем цели.
При переполнении перебора — UNKNOWN_SEARCH (не «хода нет»).

Покрытие: из каждой точки-семени (equality_lattice) жадная ходьба по
фронту; доля достижимых точек.

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_lattice_walk.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

ROOT = Path("/home/work/DSE/fronts")
sys.path.insert(0, str(ROOT / "src"))

from fractions import Fraction                     # noqa: E402
from fronts.cellmap.model import evaluate_rows, check_validity  # noqa: E402

OUT = ROOT / "experiments/eval/intermediate_pilot"
COMB_CAP = 300_000


def cells_of(rows):
    return frozenset((y, x) for x, r in enumerate(rows)
                     for y in range(x + 1) if (r >> y) & 1)


def rows_of(cs, n):
    out = [(1 << x) | 1 for x in range(n)]
    for (y, x) in cs:
        out[x] |= 1 << y
    return tuple(out)


def replay(cs, n, a):
    rows = rows_of(cs, n)
    ok, _ = check_validity(rows, n)
    if not ok:
        return None
    try:
        cost, o, _ = evaluate_rows(list(rows), a)
    except Exception:
        return None
    return max(o), cost, rows


def try_delete(c1, k, target_D, target_s, n, a, prefer):
    """k-удаление из c1: сначала из prefer-подмножества, затем полный
    перебор (с крышкой)."""
    tested = 0
    pref = sorted(prefer)
    if len(pref) == k:
        cs = c1 - set(pref)
        r = replay(cs, n, a)
        tested += 1
        if r and r[0] == target_D and r[1] == target_s:
            return pref, r[2], tested
    if k <= 0 or k > len(c1):
        return None, None, tested
    total = 1
    for i in range(1, k + 1):
        from math import comb
        total += comb(len(c1), i)
    if total > COMB_CAP:
        return None, None, -1        # UNKNOWN_SEARCH
    for kk in range(1, k + 1):
        for rem in combinations(sorted(c1), kk):
            tested += 1
            cs = c1 - set(rem)
            r = replay(cs, n, a)
            if r and r[0] == target_D and r[1] == target_s:
                return list(rem), r[2], tested
    return None, None, tested


def try_replace(c1, target_D, target_s, n, a):
    allc = [(y, x) for x in range(1, n) for y in range(1, x)]
    absent = [c for c in allc if c not in c1]
    tested = 0
    for c in sorted(c1):
        for c2 in absent:
            tested += 1
            cs = (c1 - {c}) | {c2}
            r = replay(cs, n, a)
            if r and r[0] == target_D and r[1] == target_s:
                return {"op": "replace1", "removed": [list(c)],
                        "added": [list(c2)]}, r[2], tested
    # двойная замена с крышкой
    from math import comb
    capped = comb(len(c1), 2) * comb(len(absent), 2) > COMB_CAP
    if not capped:
        for rem in combinations(sorted(c1), 2):
            for add in combinations(absent, 2):
                tested += 1
                cs = (c1 - set(rem)) | set(add)
                r = replay(cs, n, a)
                if r and r[0] == target_D and r[1] == target_s:
                    return {"op": "replace2",
                            "removed": [list(x) for x in rem],
                            "added": [list(x) for x in add]}, r[2], tested
    return None, None, (-1 if capped else tested)


def analyze_file(path):
    j = json.loads(path.read_text())
    n = len(j["profile"])
    a = [Fraction(x) for x in j["profile"]]
    pts = {}
    for p in j["points"]:
        if p.get("witness") and p.get("size") is not None:
            pts[Fraction(p["D"])] = {
                "size": p["size"],
                "cells": cells_of(tuple(int(w) for w in p["witness"])),
                "rows": [int(w) for w in p["witness"]],
                "source": p.get("source")}
    Ds = sorted(pts)
    pairs = []
    adj = {}          # D -> list of достижимых соседей ходом
    for D1, D2 in zip(Ds, Ds[1:]):
        P1, P2 = pts[D1], pts[D2]
        s1, s2 = P1["size"], P2["size"]
        ds = s1 - s2
        rec = {"file": path.name, "n": n, "D1": str(D1), "D2": str(D2),
               "s1": s1, "s2": s2, "ds": ds,
               "src1": P1["source"], "src2": P2["source"],
               "profile": [str(x) for x in j["profile"]],
               "rows1": [hex(r) for r in P1["rows"]],
               "rows2": [hex(r) for r in P2["rows"]]}
        move = None
        rows_after = None
        direction = None
        capped = False
        if ds > 0:
            mv, ra, tst = try_delete(P1["cells"], ds, D2, s2, n, a,
                                     P1["cells"] - P2["cells"])
            capped = (tst == -1)
            if mv is not None:
                move, rows_after, direction = \
                    {"op": f"delete{ds}", "cells": [list(c) for c in mv]}, ra, "fwd"
        elif ds == 0:
            mv, ra, tst = try_replace(P1["cells"], D2, s2, n, a)
            capped = (tst == -1)
            if mv is not None:
                move, rows_after, direction = mv, ra, "fwd"
        else:
            mv, ra, tst = try_delete(P2["cells"], -ds, D1, s1, n, a,
                                     P2["cells"] - P1["cells"])
            capped = (tst == -1)
            if mv is not None:
                move, rows_after, direction = \
                    {"op": f"delete{-ds}", "cells": [list(c) for c in mv]}, \
                    ra, "bwd"
        if move is None and abs(ds) <= 2:
            # смешанный обмен: из большей сети remove |ds|+1, add 1
            big, tD, tS, dd = (P1, D2, s2, ds) if ds > 0 else (P2, D1, s1, -ds)
            k = dd + 1
            from math import comb
            allc = [(y, x) for x in range(1, n) for y in range(1, x)]
            absent = [c for c in allc if c not in big["cells"]]
            mixed_capped = comb(len(big["cells"]), k) * len(absent) > COMB_CAP
            if mixed_capped:
                capped = True
            if not mixed_capped:
                for rem in combinations(sorted(big["cells"]), k):
                    for add in absent:
                        cs = (big["cells"] - set(rem)) | {add}
                        r = replay(cs, n, a)
                        if r and r[0] == tD and r[1] == tS:
                            move = {"op": f"mixed_r{k}_a1",
                                    "removed": [list(c) for c in rem],
                                    "added": [list(add)]}
                            rows_after = r[2]
                            direction = "fwd" if ds > 0 else "bwd"
                            break
                    if move:
                        break
        if move is not None:
            rec["walk"] = move
            rec["direction"] = direction
            rec["rows_after"] = [hex(r) for r in rows_after]
            rec["equals_stored_target"] = bool(
                set(cells_of(rows_after)) ==
                set(pts[D2 if direction == "fwd" else D1]["cells"]))
            adj.setdefault(D1, []).append(D2)
            adj.setdefault(D2, []).append(D1)
        else:
            rec["walk"] = None
            if capped:
                rec["search_capped"] = True
        pairs.append(rec)
    # покрытие: BFS от equality-семян
    seeds = [D for D in Ds if pts[D]["source"] == "equality_lattice"]
    seen = set(seeds)
    stack = list(seeds)
    while stack:
        D = stack.pop()
        for Dn in adj.get(D, []):
            if Dn not in seen:
                seen.add(Dn)
                stack.append(Dn)
    cov = {"file": path.name, "n": n, "points": len(Ds),
           "seeds": len(seeds), "reachable": len(seen)}
    return pairs, cov


def main():
    files = sorted(ROOT.glob("db/exact/n*/*.json"))
    t0 = time.time()
    all_pairs = []
    covs = []
    with Pool(10) as pool:
        for pairs, cov in pool.imap_unordered(analyze_file, files):
            all_pairs.extend(pairs)
            covs.append(cov)
            print(f"{cov['file']}: pairs={len(pairs)} "
                  f"walked={sum(1 for p in pairs if p['walk'])} "
                  f"cov={cov['reachable']}/{cov['points']}", flush=True)
    st = Counter()
    for p in all_pairs:
        if p["walk"] is None:
            st[("CAPPED_" if p.get("search_capped") else "NOWALK_")
               + f"ds{p['ds']}"] += 1
        else:
            st[p["walk"]["op"]] += 1
    with (OUT / "dr_lattice_walk_pairs.jsonl").open("w") as fh:
        for p in sorted(all_pairs,
                        key=lambda p: (p["file"], p["D1"])):
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    summary = {"pairs": len(all_pairs),
               "walked": sum(1 for p in all_pairs if p["walk"]),
               "moves": dict(st),
               "coverage": {"points": sum(c["points"] for c in covs),
                            "reachable": sum(c["reachable"] for c in covs),
                            "per_file": covs},
               "elapsed_s": round(time.time() - t0, 1)}
    (OUT / "dr_lattice_walk_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summary.items()
                      if k != "coverage"}, indent=1, ensure_ascii=False))
    print("coverage:", summary["coverage"]["reachable"], "/",
          summary["coverage"]["points"])


if __name__ == "__main__":
    main()
