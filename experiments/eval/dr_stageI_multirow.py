"""Этап I.3 (продолжение): минимальные многострочные corrections для 419
NO_ZERO_CORRECTION.

Порядок поиска (размер сети неизменен, полный replay каждого шага):
  (1) перенос: удаление одного источника в строке x1 + добавление одного
      в строку x2 != x1;
  (2) две замены в строках {N-2, N-1} (junction-область);
  (3) две замены в любых строках (ограничено: пары строк с заменами).
Класс поиска фиксируется в записи; если ничего не найдено —
UNKNOWN (не NO_WITNESS).

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_stageI_multirow.py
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
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments/eval"))

import dr_core as dr
from fronts.cellmap.model import check_validity
from dr_locked_shared_scan import TreeRec, e_prefix
from dr_promotion_unitorder import tree_from_rows

OUT = ROOT / "experiments/eval/intermediate_pilot"


def accept(new, b, v, H, n, size):
    if sum(r.bit_count() - 1 for r in new) != size:
        return False
    ok, _ = check_validity(new, n)
    if not ok:
        return False
    _, o = dr.eval_int(new, b)
    if max(o) != H:
        return False
    bp = tuple(b[i] + (1 if i == v else 0) for i in range(n))
    _, op = dr.eval_int(new, bp)
    return max(op) == H + 1


def search(rec):
    b = tuple(rec["b"])
    H, v = rec["H"], rec["v"]
    n = len(b)
    hyb = tuple(int(h, 16) for h in rec["raw_splice_rows"])
    size = sum(r.bit_count() - 1 for r in hyb)
    # (1) перенос: remove (x1,y1), add (x2,y2), x1 != x2
    rem = [(x, y) for x in range(1, n) for y in range(1, x)
           if (hyb[x] >> y) & 1]
    add = [(x, y) for x in range(1, n) for y in range(1, x)
           if not (hyb[x] >> y) & 1]
    for (x1, y1) in rem:
        for (x2, y2) in add:
            if x1 == x2:
                continue
            new = list(hyb)
            new[x1] &= ~(1 << y1)
            new[x2] |= 1 << y2
            new = tuple(new)
            if accept(new, b, v, H, n, size):
                return {"ops": 2, "kind": "move",
                        "removed": [x1, y1], "added": [x2, y2],
                        "rows": [hex(r) for r in new]}
    # (2)/(3) две замены
    rows_order = [n - 1, n - 2] + [x for x in range(1, n - 2)]
    rep_opts = {}
    for x in range(1, n):
        opts = []
        for y in range(1, x):
            if (hyb[x] >> y) & 1:
                for y2 in range(1, x):
                    if not (hyb[x] >> y2) & 1:
                        opts.append((y, y2))
        if opts:
            rep_opts[x] = opts
    xs = [x for x in rows_order if x in rep_opts]
    for i, x1 in enumerate(xs):
        for x2 in xs[i:]:
            if x2 < x1:
                x1, x2 = x2, x1
            for (y1, y1n) in rep_opts[x1]:
                for (y2, y2n) in rep_opts[x2]:
                    if x1 == x2 and (y2, y2n) <= (y1, y1n):
                        continue
                    new = list(hyb)
                    new[x1] = (new[x1] & ~(1 << y1)) | (1 << y1n)
                    new[x2] = (new[x2] & ~(1 << y2)) | (1 << y2n)
                    new = tuple(new)
                    if accept(new, b, v, H, n, size):
                        scope = ("last2" if {x1, x2} <= {n - 2, n - 1}
                                 else "any")
                        return {"ops": 2, "kind": f"two_replace_{scope}",
                                "replacements": [[x1, y1, y1n],
                                                 [x2, y2, y2n]],
                                "rows": [hex(r) for r in new]}
    return None


def work(rec):
    b = tuple(rec["b"])
    H, v, q = rec["H"], rec["v"], rec["q_v"]
    n = len(b)
    fix = search(rec)
    out = {"b": rec["b"], "H": H, "v": v, "q_v": q,
           "T_rows": rec["T_rows"], "T_tree": rec["T_tree"],
           "K": rec["K"], "gamma": rec["gamma"], "ell": rec["ell"],
           "signatures": rec["signatures"]}
    if fix is None:
        out["status"] = "UNKNOWN"
        return out
    out["correction"] = fix
    final = tuple(int(h, 16) for h in fix["rows"])
    t_U = tree_from_rows(final, n)
    rec_U = TreeRec(t_U, n)
    o_base = dr.eval_int(rec_U.rows, b)[1]
    e = e_prefix(b)
    B_U = rec_U.B
    K_U = max(o_base) - H
    R_U = max(0, max(e[x] + rec_U.pd[x] - H for x in range(n)))
    out.update({"status": "SPLICED_MULTIROW",
                "U_tree": rec_U.s, "B_U": B_U, "K_U": K_U, "R_U": R_U,
                "p_H_U": B_U + max(K_U, 0),
                "U_tagged": bool(b[v] + rec_U.depths[v] == H
                                 and o_base[-1] == H),
                "cert_pH_eq_q": bool(B_U + max(K_U, 0) == q),
                "cert_K_eq_q_minus_B": bool(K_U == q - B_U)})
    return out


def main():
    sp = [json.loads(l) for l in open(OUT / "dr_aligned_splice_repairs.jsonl")]
    todo = [r for r in sp if r["status"] == "NO_ZERO_CORRECTION"]
    print("multirow corrections для", len(todo))
    t0 = time.time()
    res = []
    with Pool(12) as pool:
        for i, out in enumerate(pool.imap_unordered(work, todo,
                                                    chunksize=2)):
            res.append(out)
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(todo)} ({time.time() - t0:.0f}s)",
                      flush=True)
    st = Counter(r["status"] for r in res)
    kinds = Counter(r["correction"]["kind"] for r in res
                    if r["status"] == "SPLICED_MULTIROW")
    print("statuses:", dict(st))
    print("kinds:", dict(kinds))
    okk = [r for r in res if r["status"] == "SPLICED_MULTIROW"]
    print("certs:", sum(1 for r in okk if r["cert_pH_eq_q"]),
          sum(1 for r in okk if r["cert_K_eq_q_minus_B"]),
          sum(1 for r in okk if r["U_tagged"]), "/", len(okk))
    with (OUT / "dr_aligned_splice_multirow.jsonl").open("w") as fh:
        for r in sorted(res, key=lambda r: (r["b"], r["H"], r["v"])):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
