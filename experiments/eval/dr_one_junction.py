"""OneJunctionCapNorm: решающий tree-only тест на атласе N=8..12.

Для каждой записи атласа (locked T, класс (b,H,v)) и КАЖДОГО
zero-defect Z класса ищется tagged capped W:
    E_W <= H,  b_v + d_W(v) = H,  B_W <= B_T
и cut x in [0, N-1] с
    rows(W)[0..x-1] == rows(T)[0..x-1],   rows(W)[x+1..] == rows(Z)[x+1..].
Junction row J_x = rows(W)[x] свободна.  W перечисляется как настоящее
дерево (скрытая left-edge цепь учтена в d_W автоматически);
fixed point rows(last_tree(J^x)) == J^x проверяется явно.

Условие существования x для пары (W,Z):  t(W,Z) <= min(p(W,T)+1, N-1),
где p — число совпадающих ведущих строк W и T, t — последний индекс
расхождения W и Z (-1, если совпадают).

Стратификация: N, rho, k, Phi_T, pi_T - q_v.  Статусы записи:
ALL_Z_OK / SOME_Z_OK / NO_Z_OK; минимальный сертификат для NO_Z_OK и
по одному примеру отказа Z при SOME_Z_OK.

Run: ulimit -v 4194304 && .venv/bin/python -u experiments/eval/dr_one_junction.py [atlas_path]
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

import dr_core as dr
from dr_locked_shared_scan import trees_of, e_prefix
from dr_promotion_unitorder import tree_from_rows

OUT = ROOT / "experiments/eval/intermediate_pilot"


def prefix_len(rowsA, rowsB, n):
    p = 0
    for x in range(n):
        if rowsA[x] == rowsB[x]:
            p += 1
        else:
            break
    return p


def last_diff(rowsA, rowsB, n):
    t = -1
    for x in range(n):
        if rowsA[x] != rowsB[x]:
            t = x
    return t


def process_profile(group):
    """group: (b, [records]) -> (stats, results)."""
    b = tuple(group[0]["b"])
    n = len(b)
    trees = trees_of(n)
    outs = [dr.eval_int(rec.rows, b)[1] for rec in trees]
    e = e_prefix(b)
    f = 2 * n - 2 + e[-1]
    stats = Counter()
    results = []
    for rec in group:
        H, v, C, q = rec["H"], rec["v"], rec["C"], rec["q_v"]
        T_rows = tuple(int(h, 16) for h in rec["T"]["rows"])
        B_T = rec["T"]["B"]
        zds = [i for i, r in enumerate(trees)
               if r.B == C and max(outs[i]) == H]
        cands = [i for i, r in enumerate(trees)
                 if r.B <= B_T and b[v] + r.depths[v] == H
                 and max(outs[i]) <= H]
        cand_rows = [(i, trees[i].rows,
                      prefix_len(trees[i].rows, T_rows, n))
                     for i in cands]
        z_status = []
        witness = None
        fail_Z = None
        for j in zds:
            Z_rows = trees[j].rows
            ok = None
            for i, W_rows, p in cand_rows:
                t = last_diff(W_rows, Z_rows, n)
                x = t if t > 0 else 0
                # существует x: t <= x <= min(p+1, n-1)
                if t <= min(p + 1, n - 1):
                    lo = max(t, 0)
                    ok = (i, lo, p)
                    break
            if ok is None:
                z_status.append(False)
                if fail_Z is None:
                    fail_Z = j
            else:
                z_status.append(True)
                if witness is None:
                    i, x, p = ok
                    W = trees[i]
                    J = list(W.rows)
                    t_W = tree_from_rows(tuple(J), n)
                    fixed = (trees_of(n) and
                             tuple(J) == W.rows and
                             t_W == W.t)
                    witness = {
                        "Z_rows": [hex(r) for r in Z_rows],
                        "W_rows": [hex(r) for r in W.rows],
                        "W_tree": W.s, "cut": x, "J_row": hex(J[x]),
                        "B_W": W.B, "d_W0": W.depths[0],
                        "d_T0": rec["T"]["depths"][0],
                        "bv_dW": b[v] + W.depths[v],
                        "E_W": max(outs[i]), "D_W": outs[i][-1],
                        "outputs_W": list(outs[i]),
                        "fixed_point": bool(fixed),
                        "prefix_agree_T": p}
        strat = (n, min(rec["rho"], 3), min(rec["T"]["locked"]["k"], 3),
                 min(rec["T"]["Phi"], 3),
                 max(-1, min(rec["T"]["pi_minus_q"], 3)))
        if all(z_status):
            st = "ALL_Z_OK"
        elif any(z_status):
            st = "SOME_Z_OK"
        else:
            st = "NO_Z_OK"
        stats[st] += 1
        stats[f"{st}_N{n}"] += 1
        stats[f"{st}_rho{strat[1]}"] += 1
        stats[f"{st}_k{strat[2]}"] += 1
        stats[f"{st}_Phi{strat[3]}"] += 1
        stats[f"{st}_piq{strat[4]}"] += 1
        stats["z_total"] += len(z_status)
        stats["z_ok"] += sum(z_status)
        if st != "ALL_Z_OK":
            results.append({
                "status": st, "b": list(b), "H": H, "v": v, "C": C,
                "q_v": q, "rho": rec["rho"],
                "T_rows": rec["T"]["rows"],
                "T_B": B_T, "T_locked": rec["T"]["locked"],
                "T_Phi": rec["T"]["Phi"],
                "pi_minus_q": rec["T"]["pi_minus_q"],
                "z_status": z_status,
                "fail_Z_rows": ([hex(r) for r in trees[fail_Z].rows]
                                if fail_Z is not None else None),
                "witness": witness})
        elif witness is not None and stats["ALL_Z_OK"] <= 3:
            results.append({
                "status": "ALL_Z_OK_SAMPLE", "b": list(b), "H": H,
                "v": v, "q_v": q, "rho": rec["rho"],
                "witness": witness})
    return stats, results


def main():
    atlas = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        OUT / "dr_locked_extraction_atlas.jsonl"
    groups = {}
    n_skip12 = 0
    with atlas.open() as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            groups.setdefault(tuple(rec["b"]), []).append(rec)
    print(f"profiles: {len(groups)}, records: "
          f"{sum(len(g) for g in groups.values())}", flush=True)
    t0 = time.time()
    tot = Counter()
    bad = []
    samples = []
    with Pool(12) as pool:
        for i, (stats, results) in enumerate(
                pool.imap_unordered(process_profile,
                                    list(groups.values()),
                                    chunksize=2)):
            tot.update(stats)
            for r in results:
                if r["status"] == "ALL_Z_OK_SAMPLE":
                    if len(samples) < 10:
                        samples.append(r)
                else:
                    bad.append(r)
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(groups)} ({time.time() - t0:.0f}s) "
                      f"ALL={tot['ALL_Z_OK']} SOME={tot['SOME_Z_OK']} "
                      f"NO={tot['NO_Z_OK']}", flush=True)
    summary = {"stats": dict(tot), "n_fail_records": len(bad),
               "elapsed_s": round(time.time() - t0, 1)}
    with (OUT / "dr_one_junction_fails.jsonl").open("w") as fh:
        for r in bad:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (OUT / "dr_one_junction_samples.jsonl").open("w") as fh:
        for r in samples:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT / "dr_one_junction_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()