"""Task 1, corrected form: lemma (G-inv) on a SYNTHETIC integer pool.

Theorist's correction (2026-11-28): the correct one-step lemma is (G-inv):
for EVERY budgeted intermediate state M = M_T + X, |X| = i,
D(M, b) = H + Delta, i + Delta <= K, with invariants T(M) = T,
o_{N-1}(M, b) = H and v critical on the last output, there EXISTS a good
cell e (keeps the invariants, D(M+e, b) = H + Delta - 1).

Synthetic pool (stress test, no rational profile needed): all sorted
integer profiles, N = 4..7, entry cap 3/4/5/4 by N (probe: with entries
0..3 only n=6 yields K>=1 instances, all K=1; wider caps add hundreds of
K=1 instances but K>=2 never occurs on integer pools -- K>=2 seems tied
to rational-derived b), H in [max(b)+1, f(b)-(N-1)] (same lattice as
lift_search pool (b)).  Here "tagged" = every critical leaf of the last
tree (in the integer world D - a_v is integral for all leaves).  Pool of
trees: EVERY tree T with o_{N-1}(M_T, b) = H and E_T(b) = H + K, K >= 1
(theorist's original literal formulation).

Per (instance, T, v): enumerate ALL budgeted states (BFS, dedup by rows,
budget i + Delta <= K, invariants enforced), check good-cell existence
per state (deadlocked / forced / near_bad / normal), GP comparison
against left zero-slack witnesses P (cells = C = f(b) - H, D(P,b) =
o_{N-1}(P,b) = H), exact-early anomalies (Delta = 0, i < K).

Output: intermediate_pilot/gstep_inv_synth.jsonl + gstep_inv_synth_report.md

Run:  ulimit -v 8388608 && .venv/bin/python -u experiments/eval/gstep_inv_synth.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import json as _json
_json.JSONEncoder.default = lambda self, o: (
    str(o) if isinstance(o, Fraction) else _json.JSONEncoder.default(self, o))

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")

from fronts.cellmap.model import F, evaluate_rows
from fronts import thresholds as th
from check_lemma_L import last_tree_cells, cells_of
from tree_hypothesis import gen_trees, cellmask
from lift_search import leaf_depths, cells_of_tree
import gstep_search as gs
import gstep_inv as ginv

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")


def gen_profiles(k, lo, hi_max):
    if k == 0:
        yield ()
    else:
        for v in range(lo, hi_max + 1):
            for rest in gen_profiles(k - 1, v, hi_max):
                yield (v,) + rest


def analyze_instance(tag, b, H, n, out, t0):
    b = tuple(int(x) for x in b)
    bF = tuple(F(x) for x in b)
    f = int(th.equality_zone(bF, with_witnesses=False)["f"])
    C = f - H

    witnesses = []
    for rowsW in gs.all_nets(n):
        costW = sum(x.bit_count() - 1 for x in rowsW)
        if costW != C:
            continue
        _, outsW, _ = evaluate_rows(list(rowsW), bF)
        if outsW[n - 1] == H and max(outsW) == H:
            witnesses.append((cellmask(cells_of(rowsW), n), rowsW))

    n_rec = 0
    for t in gen_trees(0, n - 1):
        cells = set()
        cells_of_tree(t, 0, n - 1, cells)
        tc = frozenset(cells)
        rowsT, B_T, outputs, _ = gs.canon(cells, n, bF)
        if outputs[n - 1] != H:
            continue
        E = max(outputs)
        K = int(E - H)
        if K < 1:
            continue
        d0 = leaf_depths(set(tc), n)
        crit = [v for v in range(n) if b[v] + d0[v] == H]
        for v in crit:
            states, n_off, capped = ginv.budgeted_states(rowsT, n, bF, H, K,
                                                         tc, v)
            hist = defaultdict(int)
            dead = forced = near_bad = 0
            anomalies = []
            gp_ok_cnt = 0
            checked = 0
            state_summaries = []
            for key, (X, E_s) in sorted(states.items(),
                                        key=lambda kv: kv[1][1]):
                Delta = E_s - H
                hist[(len(X), Delta)] += 1
                if Delta == 0:
                    if len(X) < K:
                        anomalies.append({"i": len(X), "X": sorted(X)})
                    continue
                checked += 1
                rows = list(key)
                good = gs.good_cells_from(rows, n, bF, E_s, tc)
                _, outs_s, _ = evaluate_rows(rows, bF)
                natural = [(u, x) for (u, x) in good
                           if outs_s[x] == E_s or x == n - 1]
                cls = ("deadlocked" if not good else
                       "forced" if len(good) == 1 else "normal")
                if good and not natural:
                    cls = "near_bad"
                state_summaries.append({
                    "i": len(X), "Delta": int(Delta),
                    "X": sorted(map(list, X)), "class": cls,
                    "good_cells": sorted(map(list, good)), "E": int(E_s),
                })
                if cls == "deadlocked":
                    dead += 1
                elif cls == "forced":
                    forced += 1
                elif cls == "near_bad":
                    near_bad += 1
                if good and witnesses:
                    M_mask = cellmask(cells_of(rows), n)
                    covered = any((rowsP[x] >> u) & 1
                                  for (u, x) in good
                                  for _, rowsP in witnesses)
                    gp_ok_cnt += covered
            rec = {
                "tag": tag, "n": n, "b": list(b), "H": H, "C": C, "f": f,
                "B_T": B_T, "E_T": int(E), "K": K, "v": v, "d_T0": d0,
                "pool": "synth",
                "n_witnesses_C": len(witnesses),
                "n_states": len(states), "n_offscope": n_off,
                "state_cap_hit": bool(capped),
                "hist_i_Delta": {f"{i},{d}": c for (i, d), c in
                                 sorted(hist.items())},
                "n_states_checked": checked,
                "n_deadlocked": dead, "n_forced": forced,
                "n_near_bad": near_bad, "n_gp_covered": gp_ok_cnt,
                "exact_early_anomalies": anomalies,
                "G_inv_ok": dead == 0 and not capped,
                "states": state_summaries,
            }
            if dead or capped or anomalies:
                rec["package"] = gs.package(rowsT, n, bF, tc, E, v)
            out.write(json.dumps(rec) + "\n")
            n_rec += 1
    return n_rec


def main():
    t0 = time.time()
    out = open(OUT / "gstep_inv_synth.jsonl", "w")
    total = 0
    for n, hi in ((4, 3), (5, 4), (6, 5), (7, 4)):
        for b in gen_profiles(n, 0, hi):
            f = int(th.equality_zone(tuple(F(x) for x in b),
                                     with_witnesses=False)["f"])
            for H in range(max(b) + 1, f - (n - 1) + 1):
                tag = f"synth_n{n}_b{'-'.join(map(str, b))}_H{H}"
                total += analyze_instance(tag, b, H, n, out, t0)
        out.flush()
        print(f"n={n}: total recs={total} ({time.time() - t0:.0f}s)",
              flush=True)
    out.close()

    # ---------------- report ----------------
    recs = [json.loads(l) for l in open(OUT / "gstep_inv_synth.jsonl")]
    ok = [r for r in recs if r["G_inv_ok"]]
    bad = [r for r in recs if not r["G_inv_ok"]]
    khist = defaultdict(int)
    for r in recs:
        khist[r["K"]] += 1
    lines = [
        "# (G-inv) на синтетическом целочисленном пуле",
        "",
        f"Записей (instance, T, v): {len(recs)}; "
        f"состояний всего: {sum(r['n_states'] for r in recs)} "
        f"(off-scope: {sum(r['n_offscope'] for r in recs)}). "
        f"Время: {time.time() - t0:.0f} с.",
        "",
        "Распределение по K: " + json.dumps(dict(sorted(khist.items()))),
        "",
        f"- **(G-inv) выполнена: {len(ok)}/{len(recs)}**",
        f"- нарушения / cap: {len(bad)}",
        f"- тупиковых состояний: {sum(r['n_deadlocked'] for r in recs)}",
        f"- вынужденных состояний: {sum(r['n_forced'] for r in recs)}",
        f"- near-bad состояний: {sum(r['n_near_bad'] for r in recs)}",
        f"- покрытие GP: {sum(r['n_gp_covered'] for r in recs)}/"
        f"{sum(r['n_states_checked'] for r in recs)} "
        f"(свидетелей нет в "
        f"{sum(1 for r in recs if r['n_witnesses_C'] == 0)} записях)",
        f"- аномалий 'раннего exact': "
        f"{sum(len(r['exact_early_anomalies']) for r in recs)}",
        "",
        "## Нарушения (G-inv) / deadlocked-состояния",
    ]
    for r in bad[:40]:
        lines.append(
            f"- {r['tag']} v={r['v']} K={r['K']} states={r['n_states']} "
            f"dead={r['n_deadlocked']} cap={r['state_cap_hit']}")
    lines += ["", "## Вынужденные состояния (первая сотня)", ""]
    nf = 0
    for r in recs:
        for s in r["states"]:
            if s["class"] == "forced" and nf < 100:
                lines.append(
                    f"- {r['tag']} v={r['v']} i={s['i']} "
                    f"Delta={s['Delta']} cell={s['good_cells']}")
                nf += 1
    (OUT / "gstep_inv_synth_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:20]))


if __name__ == "__main__":
    main()
