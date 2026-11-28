"""Task 1, corrected form (theorist 2026-11-28): lemma (G-inv).

Theorist's correction: after one repair the network M_T + X is non-canonical;
(G1) for the canonical base does NOT induct by K.  The correct one-step
lemma is (G-inv): for EVERY budgeted intermediate state

    M = M_T + X,   |X| = i,   D(M, b) = H + Delta,   i + Delta <= K,

satisfying the invariants
    1. T(M) = T                      (last tree preserved)
    2. o_{N-1}(M, b) = H and v is critical on the last output
there EXISTS a good cell e: adding e keeps 1-2 and D(M + e, b) = H+Delta-1.

This script enumerates, per real intermediate point and per last tree T of
an optimal network with o_{N-1}(M_T, b) = H, E_T(b) = H + K, K >= 1, and
per critical tagged leaf v, ALL budgeted states (BFS over cell additions,
dedup by rows, budget filter i + Delta <= K, invariants 1-2 enforced),
and for each state with Delta >= 1 checks good-cell existence:

  deadlocked state : 0 good cells                    -> (G-inv) would fail
  forced state     : exactly 1 good cell
  normal           : >= 2
  near_bad         : good cell only outside "natural" rows
                      (row x critical at this state or x == N-1)

Also: GP comparison per state (some good cell in a left zero-slack witness
P \\ M?  min |P \\ M|), anomaly states with Delta == 0 and i < K (an exact
network cheaper than B_T + K would contradict s_=q), off-scope state count
(budget ok but tree/output/criticality broken).  Full package for
deadlocked / forced / near_bad states.

Output: intermediate_pilot/gstep_inv.jsonl + gstep_inv_report.md

Run:  ulimit -v 8388608 && .venv/bin/python -u experiments/eval/gstep_inv.py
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

from fronts.cellmap.model import F, evaluate_rows, valid_row
from fronts.cellmap import all_networks
from fronts import thresholds as th
from check_lemma_L import last_tree_cells, cells_of
from realized_triples import PROFS
from tree_hypothesis import cellmask
from lift_search import leaf_depths
import gstep_search as gs

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")

STATE_CAP = 200000


def budgeted_states(rowsT, n, b, H, K, cellsT, v):
    """All budgeted states with invariants 1-2, keyed by rows tuple.

    Returns (states, n_offscope) where states maps rows-tuple ->
    (X frozenset, E); offscope counts budget-feasible additions that broke
    the tree / last output / criticality.
    """
    outputsT = [0] * n
    _, outs0, _ = evaluate_rows(list(rowsT), b)
    E0 = max(outs0)
    states = {tuple(rowsT): (frozenset(), E0)}
    frontier = [tuple(rowsT)]
    n_offscope = 0
    for i in range(1, K):          # i <= K - Delta, Delta >= 1
        new_frontier = []
        for key in frontier:
            X, E = states[key]
            rows = list(key)
            for u, x in gs.candidates(rows, n):
                if (u, x) in X:
                    continue
                res = gs.try_add(rows, n, b, u, x)
                if res is None:
                    continue
                rows2, outs2 = res
                E2 = max(outs2)
                if len(X) + 1 + (E2 - H) > K:
                    continue                       # budget violated
                k2 = tuple(rows2)
                if k2 in states:
                    continue
                tree2 = last_tree_cells(cells_of(rows2), n)
                if tree2 != cellsT or outs2[n - 1] != H:
                    n_offscope += 1
                    continue
                d2 = leaf_depths(tree2, n)
                if b[v] + d2[v] != H:
                    n_offscope += 1
                    continue
                if len(states) >= STATE_CAP:
                    return states, n_offscope, True
                states[k2] = (X | {(u, x)}, E2)
                new_frontier.append(k2)
        frontier = new_frontier
    return states, n_offscope, False


def analyze_profile(name, a, rs, out, t0):
    n = len(a)
    nets = []
    for rows in gs.all_nets(n):
        cost, outputs, _ = evaluate_rows(list(rows), a)
        nets.append((rows, cost, outputs))
    n_rec = 0
    for r in rs:
        D = Fraction(r["D"])
        H = D.numerator // D.denominator
        b = tuple(H + gs.ceil_f(av - D) for av in a)
        f = int(th.equality_zone(tuple(F(x) for x in b),
                                 with_witnesses=False)["f"])
        C = f - H
        tagged = sorted(v for v in range(n) if (D - a[v]).denominator == 1)
        chi = [int(v in tagged) for v in range(n)]
        s_eq = r["s_eq"]

        trees = {}
        for rows, cost, outputs in nets:
            if cost != s_eq or max(outputs) != D:
                continue
            tc = last_tree_cells(cells_of(rows), n)
            trees.setdefault(tc, 0)
            trees[tc] += 1

        witnesses = []
        for rowsW, _, _ in nets:
            costW = sum(x.bit_count() - 1 for x in rowsW)
            if costW != C:
                continue
            _, outsW, _ = evaluate_rows(list(rowsW), b)
            if outsW[n - 1] == H and max(outsW) == H:
                witnesses.append(
                    (cellmask(cells_of(rowsW), n), rowsW, list(outsW)))

        for tc, cnt in sorted(trees.items(), key=lambda kv: len(kv[0])):
            rowsT, B_T, outputs, _ = gs.canon(set(tc), n, b)
            dT = outputs[n - 1]
            if dT != H:
                continue
            E = max(outputs)
            K = int(E - H)
            if K < 1:
                continue
            d0 = leaf_depths(set(tc), n)
            crit = [v for v in tagged if b[v] + d0[v] == H]
            if not crit:
                continue
            for v in crit:
                states, n_off, capped = budgeted_states(
                    rowsT, n, b, H, K, tc, v)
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
                    good = gs.good_cells_from(rows, n, b, E_s, tc)
                    _, outs_s, _ = evaluate_rows(rows, b)
                    natural = [(u, x) for (u, x) in good
                               if outs_s[x] == E_s or x == n - 1]
                    cls = ("deadlocked" if not good else
                           "forced" if len(good) == 1 else "normal")
                    if good and not natural:
                        cls = "near_bad"
                    if cls != "normal":
                        hist_cls = cls
                    else:
                        hist_cls = "normal"
                    state_summaries.append({
                        "i": len(X), "Delta": int(Delta),
                        "X": sorted(map(list, X)),
                        "class": hist_cls,
                        "good_cells": sorted(map(list, good)),
                        "E": int(E_s),
                    })
                    if cls == "deadlocked":
                        dead += 1
                    elif cls == "forced":
                        forced += 1
                    elif cls == "near_bad":
                        near_bad += 1
                    if good and witnesses:
                        covered = False
                        best_diff = None
                        M_mask = cellmask(cells_of(rows), n)
                        for u, x in good:
                            for Pm, rowsP, _ in witnesses:
                                if (rowsP[x] >> u) & 1:
                                    covered = True
                                    diff = C - (bin(Pm & M_mask).count("1")
                                                - n)
                                    if best_diff is None or diff < best_diff:
                                        best_diff = diff
                        if covered:
                            gp_ok_cnt += 1
                rec = {
                    "profile": name, "D": r["D"], "n": n, "H": H, "C": C,
                    "f": f, "b": list(b), "chi": chi, "B_T": B_T,
                    "E_T": int(E), "K": K, "d_T0": d0, "r": r["r"],
                    "s_eq": s_eq, "q": r["q"], "v": v,
                    "n_opt_with_tree": cnt,
                    "n_witnesses_C": len(witnesses),
                    "n_states": len(states), "n_offscope": n_off,
                    "state_cap_hit": bool(capped),
                    "hist_i_Delta": {f"{i},{d}": c for (i, d), c in
                                     sorted(hist.items())},
                    "n_states_checked": checked,
                    "n_deadlocked": dead, "n_forced": forced,
                    "n_near_bad": near_bad,
                    "n_gp_covered": gp_ok_cnt,
                    "exact_early_anomalies": anomalies,
                    "G_inv_ok": dead == 0 and not capped,
                    "states": state_summaries,
                }
                if dead or capped or anomalies:
                    rec["package"] = gs.package(rowsT, n, b, tc, E, v)
                out.write(json.dumps(rec) + "\n")
                n_rec += 1
    print(f"{name}: inv recs={n_rec} ({time.time() - t0:.0f}s)", flush=True)
    return n_rec


def main():
    t0 = time.time()
    zrecs = [json.loads(l) for l in open(OUT / "zonal_certificates.jsonl")]
    by_prof = defaultdict(list)
    for r in zrecs:
        by_prof[r["profile"]].append(r)
    out = open(OUT / "gstep_inv.jsonl", "w")
    total = 0
    for name, rs in by_prof.items():
        total += analyze_profile(name, PROFS[name], rs, out, t0)
        out.flush()
    out.close()

    recs = [json.loads(l) for l in open(OUT / "gstep_inv.jsonl")]
    ok = [r for r in recs if r["G_inv_ok"]]
    bad = [r for r in recs if not r["G_inv_ok"]]
    lines = [
        "# Проверка леммы (G-inv) на всех бюджетированных состояниях",
        "",
        f"Записей (point, T, v) с K>0: {len(recs)}; "
        f"состояний всего: {sum(r['n_states'] for r in recs)} "
        f"(off-scope: {sum(r['n_offscope'] for r in recs)}). "
        f"Время: {time.time() - t0:.0f} с.",
        "",
        f"- **(G-inv) выполнена (нет тупиковых состояний): "
        f"{len(ok)}/{len(recs)}**",
        f"- тупиковые состояния есть / cap: {len(bad)}",
        f"- вынужденных состояний (ровно 1 хорошая ячейка): "
        f"{sum(r['n_forced'] for r in recs)}",
        f"- near-bad состояний: {sum(r['n_near_bad'] for r in recs)}",
        f"- состояний с покрытием GP: "
        f"{sum(r['n_gp_covered'] for r in recs)}/"
        f"{sum(r['n_states_checked'] for r in recs)}",
        f"- аномалий 'раннего exact' (Delta=0, i<K): "
        f"{sum(len(r['exact_early_anomalies']) for r in recs)}",
        "",
        "## Нарушения (G-inv)",
    ]
    for r in bad[:30]:
        lines.append(
            f"- {r['profile']} D={r['D']} v={r['v']} K={r['K']} "
            f"states={r['n_states']} dead={r['n_deadlocked']} "
            f"cap={r['state_cap_hit']}")
    lines += ["", "## Вынужденные состояния (первая двадцатка)", ""]
    nf = 0
    for r in recs:
        for s in r["states"]:
            if s["class"] == "forced" and nf < 20:
                lines.append(
                    f"- {r['profile']} D={r['D']} v={r['v']} "
                    f"i={s['i']} Delta={s['Delta']} cell={s['good_cells']}")
                nf += 1
    (OUT / "gstep_inv_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:20]))


if __name__ == "__main__":
    main()
