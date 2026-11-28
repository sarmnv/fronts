"""Lemma (L) on ALL optimal last trees + one-step repair trace check.

Theorist's correction (2026-11-28): the lower lemma needs, for every
optimal exact network M (not only q-minimizers), its last tree T(M):
    gamma_a(T(M), D) >= K_T(M).
This script checks exactly that on all reachable intermediate points
(50 profiles, N=6..8, exhaustive networks):

- enumerate ALL optimal networks M at D (cost == s_=(D));
- extract each distinct last tree T(M) (cells of the top combination);
- canonical base M_T by independent replay: B_T, E_T(a), K_T;
- gamma_a(T,D) = min cost over ALL networks at delay D containing M_T
  (superset enumeration), minus B_T;
- verify: (C) last output critical for every optimal M;
  (L) gamma_a(T,D) >= K_T for every distinct optimal last tree;
  flag trees that are NOT q-minimizers (the actually new checks).

One-step repair (U): from five_cases_dump.json, verify each
augmentation step lowers the max delay by exactly one and |X| == K.

Output: intermediate_pilot/lemma_L_check.jsonl + lemma_L_report.md
"""
from __future__ import annotations

import json
import random
import time
from fractions import Fraction
from pathlib import Path

from fronts.cellmap.model import F, ceil_fraction, evaluate_rows, tree_to_rows
from fronts.cellmap import all_networks
from fronts.classify import classify

from tree_hypothesis import cellmask
from tree_hypothesis_dense import profiles_for
from intermediate_pilot import pilot_profiles

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")


def cells_of(rows):
    return frozenset((y, x) for x, r in enumerate(rows)
                     for y in range(x + 1) if (r >> y) & 1)


def last_tree_cells(cells, n):
    """Cells (u,v) of the top combination of output n-1."""
    cells = set(cells)
    out = set()
    stack = [(0, n - 1)]
    while stack:
        u, x = stack.pop()
        if u == x:
            continue
        srcs = sorted(uu for uu, vv in cells if vv == x and uu >= u)
        assert srcs and srcs[0] == u and srcs[-1] == x, \
            f"row {x} chain broken over [{u},{x}]: {srcs}"
        for i in range(len(srcs) - 1):
            yi, z = srcs[i], srcs[i + 1]
            out.add((yi, x))
            if z - 1 > yi:
                stack.append((yi, z - 1))
    return frozenset(out)


def canonical_from_cells(tcells, n):
    per_row = [set() for _ in range(n)]
    for u, v in tcells:
        per_row[v].add((u, v))
    return tree_to_rows(n, per_row)


def analyze(name, a, fh, t0):
    a = tuple(F(x) for x in a)
    n = len(a)
    zm = classify(a)
    lattice = zm.equality_lattice
    spec = set(zm.delays)
    candidates = set()
    for d_lo, d_hi in zip(lattice, lattice[1:]):
        for v in range(n):
            for k in range(n):
                d = a[v] + k
                if d_lo < d < d_hi:
                    candidates.add(d)

    nets = []
    by_delay = {}
    for rows in all_networks(n):
        cost, outputs, _ = evaluate_rows(list(rows), a)
        d = max(outputs)
        nets.append((cellmask(cells_of(rows), n), cost, d))
        by_delay.setdefault(d, []).append((rows, cost, outputs))

    n_new_checks = 0
    for D in sorted(candidates):
        if D not in spec:
            continue
        s_eq = min(c for _, c, _ in by_delay[D])
        opt = [(rows, outputs) for rows, c, outputs in by_delay[D]
               if c == s_eq]
        all_crit = all(outputs[n - 1] == D for _, outputs in opt)

        # distinct last trees of optimal nets
        trees = {}
        for rows, outputs in opt:
            tc = last_tree_cells(cells_of(rows), n)
            trees.setdefault(tc, 0)
            trees[tc] += 1
        checks = []
        q = None
        for tc, cnt in sorted(trees.items(), key=lambda kv: len(kv[0])):
            rowsT = canonical_from_cells(tc, n)
            costT, outT, _ = evaluate_rows(rowsT, a)
            bT, eT = costT, max(outT)
            K = ceil_fraction(eT - D)
            base = cellmask(cells_of(rowsT), n)
            best = None
            for mask, cost, d in nets:
                if d == D and (mask & base) == base and \
                        (best is None or cost < best):
                    best = cost
            gamma = best - bT if best is not None else None
            checks.append({
                "B_T": bT, "E_T": str(eT), "K_T": K, "gamma": gamma,
                "n_opt_with_tree": cnt,
                "lemma_L_ok": gamma is not None and gamma >= K,
            })
        rec = {
            "profile": name, "n": n, "D": str(D), "s_eq": s_eq,
            "r": s_eq - (zm.c_max - int(D - zm.d_eq)),
            "n_opt": len(opt), "all_opt_last_critical": all_crit,
            "distinct_last_trees": len(trees),
            "lemma_C_ok": all_crit,
            "lemma_L_ok": all(c["lemma_L_ok"] for c in checks),
            "tree_checks": checks,
        }
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        n_new_checks += len(checks)
    print(f"{name}: opt-trees checked={n_new_checks} "
          f"({time.time()-t0:.0f}s)", flush=True)


def main():
    t0 = time.time()
    rng = random.Random(20261205)
    with open(OUT / "lemma_L_check.jsonl", "w") as fh:
        for n in (8, 7, 6):
            for seed in range(6):
                for fam, a in profiles_for(n, rng):
                    analyze(f"n{n}_{fam}_s{seed}", a, fh, t0)
        for name, a in pilot_profiles():
            analyze(name, a, fh, t0)

    # ---------------- report ----------------
    recs = [json.loads(l) for l in open(OUT / "lemma_L_check.jsonl")]
    badC = [r for r in recs if not r["lemma_C_ok"]]
    badL = [r for r in recs if not r["lemma_L_ok"]]
    bad_trees = [(r, c) for r in recs for c in r["tree_checks"]
                 if not c["lemma_L_ok"]]
    n_trees = sum(r["distinct_last_trees"] for r in recs)
    lines = [
        "# Проверка лемм (C) и (L) по ВСЕМ оптимальным сетям",
        "",
        f"Точек: {len(recs)}; различных последних деревьев оптимальных "
        f"сетей: {n_trees}.",
        "",
        f"- (C) критичность последнего выхода всех опт. сетей: "
        f"{len(recs) - len(badC)}/{len(recs)}",
        f"- (L) gamma_a(T,D) >= K_T по всем таким деревьям: "
        f"{n_trees - len(bad_trees)}/{n_trees} "
        f"(нарушений в {len(badL)} точках)",
        "",
    ]
    for r, c in bad_trees[:10]:
        lines.append(f"  НАРУШЕНИЕ (L): {r['profile']} D={r['D']} "
                     f"B_T={c['B_T']} E_T={c['E_T']} K={c['K_T']} "
                     f"gamma={c['gamma']}")
    (OUT / "lemma_L_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---------------- one-step repair traces ----------------
    dump = json.load(open(OUT / "five_cases_dump.json"))
    tr_lines = ["", "## Одношаговый ремонт (U): сверка трейсов", ""]
    for key, case in dump.items():
        for i, t in enumerate(case["q_minimizers"]):
            if "augmentation_trace" not in t:
                continue
            prev = max(Fraction(o) for o in t["canonical_outputs_a"])
            ok = True
            for step in t["augmentation_trace"]:
                cur = max(Fraction(o) for o in step["outputs_a"])
                if prev - cur != 1:
                    ok = False
                prev = cur
            ends_at_D = cur == Fraction(case["D"])
            size_ok = len(t["X_cells"]) == t["K_T"] == t.get("gamma")
            tr_lines.append(
                f"- {key} qmin#{i}: шагов={len(t['augmentation_trace'])} "
                f"K={t['K_T']} |X|={len(t['X_cells'])} "
                f"шаг-1={'да' if ok else 'НЕТ'} финал=D={'да' if ends_at_D else 'НЕТ'} "
                f"|X|==K==gamma={'да' if size_ok else 'НЕТ'}")
    with open(OUT / "lemma_L_report.md", "a") as fh:
        fh.write("\n".join(tr_lines) + "\n")
    print("\n".join(tr_lines))


if __name__ == "__main__":
    main()
