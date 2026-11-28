"""Task 1 (theorist 2026-11-28): G-step kernels + GP import from left witnesses.

Setting, integer tagged form, single marking v.  Pool of trees: the
distinct LAST TREES OF OPTIMAL NETWORKS at every real intermediate point
(a, D) of zonal_certificates.jsonl (lemma (C) guarantees a tagged-critical
leaf there; for an arbitrary tree with o_{N-1}(M_T, b) = H a marked leaf
need not exist at all).  For each such tree T with

    o_{N-1}(M_T, b) = H,   E_T(b) = H + K,  K >= 1,

where b_v = H + ceil(a_v - D), H = floor(D), and every critical tagged
leaf v of the last tree (b_v + d_T(v) = H; critical => D - a_v integer,
so "tagged" is automatic), enumerate ALL valid one-cell additions
e = (u, x) to the canonical base M_T and record: tree preserved?  last
output still H?  v still critical?  Delta E.

Good addition (G-step): Delta E == -1 AND last tree preserved (then the
other two are automatic, still recorded).  Per (point, T, v):
  n_good == 0  -> counterexample kernel; exact gamma_b(T, H) by bounded
                  combination search (repair may need joint cells)
  n_good == 1  -> forced cell (candidate construction for the proof)
  no good cell in "natural" rows (row x critical or x == N-1) but some
               -> near-bad (non-obvious cell)
Chain check: DFS, longest chain of consecutive unit steps each preserving
T; chain_len == K <=> full unit repair of the slack exists.

GP check (hypothesis): left zero-slack witnesses
    P: cells(P) = C = f(b) - H,  D(P, b) = o_{N-1}(P, b) = H
(exhaustive all_networks on b).  Is some good cell in P \\ M_T?  Records
min |P \\ M_T| over covering witnesses and one covering witness package.

Full verifiable package (rows hex, last tree, outputs, critical outputs,
prefix slacks, candidate table, good additions, covering witness) is saved
for every kernel / forced / near-bad / broken-chain record.

Output: intermediate_pilot/gstep_search.jsonl + gstep_report.md

Run:  ulimit -v 8388608 && .venv/bin/python -u experiments/eval/gstep_search.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import json as _json
_json.JSONEncoder.default = lambda self, o: (
    str(o) if isinstance(o, Fraction) else _json.JSONEncoder.default(self, o))

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")

from fronts.cellmap.model import F, evaluate_rows, tree_to_rows, valid_row
from fronts.cellmap import all_networks
from fronts import thresholds as th
from check_lemma_L import last_tree_cells, cells_of
from realized_triples import PROFS
from tree_hypothesis import gen_trees, cellmask
from lift_search import cells_of_tree, leaf_depths

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")


def ceil_f(x):
    return -((-x.numerator) // x.denominator)


NETS = {}


def all_nets(n):
    if n not in NETS:
        NETS[n] = all_networks(n)
    return NETS[n]


def canon(cells, n, b):
    per_row = [set() for _ in range(n)]
    for u, v in cells:
        per_row[v].add((u, v))
    rows = tree_to_rows(n, per_row)
    cost, outputs, levels = evaluate_rows(rows, b)
    return rows, cost, outputs, levels


def candidates(rows, n):
    """All one-cell additions (u, x) not present in rows."""
    for x in range(1, n):
        for u in range(1, x):
            if not (rows[x] >> u) & 1:
                yield u, x


def try_add(rows, n, b, u, x):
    """rows + cell (u, x): (rows2, outputs2) or None if invalid."""
    rows2 = list(rows)
    rows2[x] |= 1 << u
    if not valid_row(rows2, x, rows2[x]):
        return None
    try:
        _, outs, _ = evaluate_rows(rows2, b)
    except ValueError:
        return None
    return rows2, outs


def good_cells_from(rows, n, b, E, cellsT):
    """Good additions from the current net: dE == -1, last tree == cellsT."""
    good = []
    for u, x in candidates(rows, n):
        res = try_add(rows, n, b, u, x)
        if res is None:
            continue
        rows2, outs2 = res
        if max(outs2) != E - 1:
            continue
        if last_tree_cells(cells_of(rows2), n) != cellsT:
            continue
        good.append((u, x))
    return good


def chain_length(rowsT, n, b, E, K, cellsT):
    """Longest chain of consecutive unit steps preserving T (DFS, <= K)."""
    best = 0

    def dfs(rows, curE, added, left):
        nonlocal best
        if left == 0 or curE <= 0:
            return
        for u, x in good_cells_from(rows, n, b, curE, cellsT):
            if (u, x) in added:
                continue
            res = try_add(rows, n, b, u, x)
            if res is None:
                continue
            rows2, _ = res
            depth = K - left + 1
            if depth > best:
                best = depth
            if depth < K:
                dfs(rows2, curE - 1, added | {(u, x)}, left - 1)

    dfs(rowsT, E, frozenset(), K)
    return best


def gamma_exact(rowsT, n, b, H, cap):
    """min #extra cells so that the network reaches max output <= H."""
    cands = list(candidates(rowsT, n))
    for d in range(1, cap + 1):
        for combo in combinations(cands, d):
            rows = list(rowsT)
            for u, x in combo:
                rows[x] |= 1 << u
            try:
                _, outs, _ = evaluate_rows(rows, b)
            except ValueError:
                continue
            if max(outs) <= H:
                return d, [list(c) for c in combo]
    return None, None


def package(rows, n, b, cellsT, E, v):
    _, outs, _ = evaluate_rows(list(rows), b)
    dT = leaf_depths(set(cellsT), n)
    return {
        "network_rows_hex": [hex(r) for r in rows],
        "last_tree": sorted(cellsT),
        "outputs_b": [int(o) for o in outs],
        "critical_outputs": [x for x in range(n) if outs[x] == E],
        "prefix_slacks": [int(E - o) for o in outs],
        "d_T": dT,
        "marked_v": v,
        "b_v_plus_d_T_v": int(b[v] + dT[v]) if v is not None else None,
    }


def analyze_profile(name, a, rs, out, t0):
    """All points of one profile; networks on a are evaluated once."""
    n = len(a)
    nets = []
    for rows in all_nets(n):
        cost, outputs, _ = evaluate_rows(list(rows), a)
        nets.append((rows, cost, outputs))
    n_rec = 0
    n_gap_pos = 0
    for r in rs:
        D = Fraction(r["D"])
        H = D.numerator // D.denominator
        b = tuple(H + ceil_f(av - D) for av in a)
        f = int(th.equality_zone(tuple(F(x) for x in b),
                                 with_witnesses=False)["f"])
        C = f - H
        tagged = sorted(v for v in range(n) if (D - a[v]).denominator == 1)
        chi = [int(v in tagged) for v in range(n)]
        s_eq = r["s_eq"]

        # distinct last trees of optimal networks
        trees = {}
        for rows, cost, outputs in nets:
            if cost != s_eq or max(outputs) != D:
                continue
            tc = last_tree_cells(cells_of(rows), n)
            trees.setdefault(tc, 0)
            trees[tc] += 1

        # left zero-slack witnesses on b (once per point)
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
            rowsT, B_T, outputs, _ = canon(set(tc), n, b)
            dT = outputs[n - 1]
            if dT != H:
                n_gap_pos += 1     # gap > 0: outside the G-step setting
                continue
            E = max(outputs)
            K = int(E - H)
            if K < 1:
                continue           # K == 0: already exact, nothing to repair
            d0 = leaf_depths(set(tc), n)
            crit = [v for v in tagged if b[v] + d0[v] == H]
            base = {
                "profile": name, "D": r["D"], "n": n, "H": H, "C": C,
                "f": f, "b": list(b), "chi": chi, "B_T": B_T,
                "E_T": int(E), "K": K, "d_T0": d0, "r": r["r"],
                "s_eq": s_eq, "q": r["q"],
                "n_opt_with_tree": cnt,
                "n_witnesses_C": len(witnesses),
            }
            if not crit:
                rec = dict(base)
                rec.update({"class": "opt_tree_no_critical_v", "v": None,
                            "package": package(rowsT, n, b, tc, E, None)})
                out.write(json.dumps(rec) + "\n")
                n_rec += 1
                continue
            T_mask = cellmask(cells_of(rowsT), n)
            for v in crit:
                rec = dict(base)
                rec["v"] = v
                cands = []
                for u, x in candidates(rowsT, n):
                    res = try_add(rowsT, n, b, u, x)
                    if res is None:
                        cands.append({"cell": [u, x], "valid": False})
                        continue
                    rows2, outs2 = res
                    E2 = max(outs2)
                    tree2 = last_tree_cells(cells_of(rows2), n)
                    preserved = tree2 == tc
                    d2 = leaf_depths(tree2, n)
                    cands.append({
                        "cell": [u, x], "valid": True,
                        "tree_preserved": bool(preserved),
                        "last_output_H": bool(outs2[n - 1] == H),
                        "v_critical": bool(b[v] + d2[v] == H),
                        "dE": int(E2 - E),
                        "row_x_critical": bool(outputs[x] == E),
                        "x_is_last": x == n - 1,
                    })
                good = [c for c in cands if c.get("dE") == -1
                        and c.get("tree_preserved")]
                n_good = len(good)
                natural = [c for c in good if c["row_x_critical"]
                           or c["x_is_last"]]
                cls = ("counterexample" if n_good == 0 else
                       "forced" if n_good == 1 else "normal")
                if n_good > 0 and not natural:
                    cls = "near_bad"
                rec.update({
                    "class": cls, "n_candidates": len(cands),
                    "n_valid": sum(1 for c in cands if c.get("valid")),
                    "n_good": n_good,
                    "good_cells": [c["cell"] for c in good],
                    "good_natural": [c["cell"] for c in natural],
                    "candidates": cands,
                })
                rec["chain_len"] = chain_length(rowsT, n, b, E, K, tc)
                rec["chain_full"] = rec["chain_len"] == K
                if n_good == 0:
                    g, gcells = gamma_exact(rowsT, n, b, H,
                                            cap=min(K + 2, 6))
                    rec["gamma_exact"] = g
                    rec["gamma_cells"] = gcells
                if n_good > 0 and witnesses:
                    best = None
                    for c in good:
                        u, x = c["cell"]
                        for Pm, rowsP, outsP in witnesses:
                            if (rowsP[x] >> u) & 1:
                                diff = C - (bin(Pm & T_mask).count("1")
                                            - n)
                                if best is None or diff < best[0]:
                                    best = (diff, rowsP, outsP, (u, x))
                    if best is not None:
                        diff, rowsP, outsP, cell = best
                        rec["GP_ok"] = True
                        rec["GP_min_P_minus_MT"] = diff
                        rec["GP_cell"] = list(cell)
                        rec["GP_witness_rows_hex"] = [hex(x) for x in rowsP]
                        rec["GP_witness_outputs_b"] = [int(o) for o in outsP]
                    else:
                        rec["GP_ok"] = False
                if cls in ("counterexample", "forced", "near_bad") \
                        or not rec["chain_full"]:
                    rec["package"] = package(rowsT, n, b, tc, E, v)
                out.write(json.dumps(rec) + "\n")
                n_rec += 1
    print(f"{name}: recs={n_rec} (gap>0 trees skipped: {n_gap_pos}) "
          f"({time.time() - t0:.0f}s)", flush=True)
    return n_rec, n_gap_pos


def main():
    t0 = time.time()
    zrecs = [json.loads(l) for l in open(OUT / "zonal_certificates.jsonl")]
    by_prof = defaultdict(list)
    for r in zrecs:
        by_prof[r["profile"]].append(r)

    out = open(OUT / "gstep_search.jsonl", "w")
    total = 0
    gap_pos = 0
    for name, rs in by_prof.items():
        nr, ng = analyze_profile(name, PROFS[name], rs, out, t0)
        total += nr
        gap_pos += ng
        out.flush()
    out.close()

    # ---------------- report ----------------
    recs = [json.loads(l) for l in open(OUT / "gstep_search.jsonl")]
    tv = [r for r in recs if r["v"] is not None]
    kernels = [r for r in tv if r["class"] == "counterexample"]
    forced = [r for r in tv if r["class"] == "forced"]
    near_bad = [r for r in tv if r["class"] == "near_bad"]
    normal = [r for r in tv if r["class"] == "normal"]
    chain_broken = [r for r in tv if not r["chain_full"]]
    nocrit = [r for r in recs if r["class"] == "opt_tree_no_critical_v"]
    with_good = [r for r in tv if r["n_good"] > 0]
    gp = [r for r in with_good if r.get("GP_ok")]
    gp_bad = [r for r in with_good if not r.get("GP_ok")]
    lines = [
        "# G-step: ядра индукции одноячеечного ремонта слака",
        "",
        f"Точек: {len(zrecs)}, записей (point, T, v): {len(tv)}; "
        f"деревьев оптимальных сетей с gap>0 (вне постановки): {gap_pos}; "
        f"деревьев без критичного tagged-листа: {len(nocrit)}. "
        f"Время: {time.time() - t0:.0f} с.",
        "",
        "## Классы (по (T, v) с o_{{N-1}}=H, K>0)",
        f"- normal (>= 2 хороших ячейки): {len(normal)}",
        f"- **forced (ровно одна хорошая ячейка): {len(forced)}**",
        f"- **near_bad (хорошая ячейка только вне 'естественных' строк): "
        f"{len(near_bad)}**",
        f"- **counterexample (хорошей ячейки нет): {len(kernels)}**",
        f"- цепочка unit-шагов неполная (chain_len < K): "
        f"{len(chain_broken)}",
        "",
        "## (GP) импорт хорошей ячейки из левых нуль-слаковых свидетелей",
        f"- покрыто (good cell in P \\\\ M_T): {len(gp)}/{len(with_good)}",
        f"- НЕ покрыто: {len(gp_bad)}",
        "",
        "## Counterexample kernels (полный перебор, gamma exact)",
    ]
    for r in kernels[:40]:
        lines.append(
            f"- {r['profile']} D={r['D']} v={r['v']} B_T={r['B_T']} "
            f"K={r['K']} E_T={r['E_T']} gamma={r.get('gamma_exact')} "
            f"gamma_cells={r.get('gamma_cells')}")
    lines += ["", "## Forced cells", ""]
    for r in forced[:20]:
        lines.append(
            f"- {r['profile']} D={r['D']} v={r['v']} K={r['K']} "
            f"cell={r['good_cells']} GP={'да' if r.get('GP_ok') else 'нет'}")
    lines += ["", "## Неполные цепочки", ""]
    for r in chain_broken[:20]:
        lines.append(
            f"- {r['profile']} D={r['D']} v={r['v']} K={r['K']} "
            f"chain={r['chain_len']}/{r['K']} class={r['class']} "
            f"n_good={r['n_good']}")
    if nocrit:
        lines += ["", "## Деревья без критичного tagged-листа (нарушение (C)?)",
                  ""]
        for r in nocrit[:20]:
            lines.append(f"- {r['profile']} D={r['D']} B_T={r['B_T']} "
                         f"K={r['K']}")
    (OUT / "gstep_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:30]))


if __name__ == "__main__":
    main()
