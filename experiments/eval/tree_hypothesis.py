"""Strong tree hypothesis check (theorist's assignment, 2026-11-28).

Hypothesis: for an intermediate candidate D (D_j < D < D_{j+1})

    s_=(D) = b_D = min{B_T : D_T(a) = E_T(a) = D} = 2N-2 - max{d_T(0): ...}

For every profile and EVERY candidate D = a_v + k in (D_j, D_{j+1}),
including unreachable ones:

- enumerate ALL ordered full binary trees with N leaves (Catalan many);
- per tree: D_T (root level on a), d_T(0), B_T = 2N-2-d_T(0)
  (cross-checked against an independent replay of the canonical
  network M_T: cost == B_T, last output == D_T);
- E_T = D(M_T, a) by exact replay;
- T_D      = {T : D_T = D}
- T_D^=    = {T : D_T = E_T = D},   b_D = min B_T over T_D^=
- compare b_D with the exhaustive s_=(D) (all_networks is the exact
  method; unreachable candidates have s_=(D) = None);

Records, per theorist's list:
  1. reachable D with empty T_D^=        -> immediate counterexample
  2. b_D != s_=(D)
  3. trees with D_T = D, B_T < s_=(D), E_T > D (killed by the E-filter)
  4. old price q(a,D) = min_{T in T_D} B_T + ceil(E_T - D):
     does the E_T = D filter close the whole gap?
  5. gamma_a(T,D) for the argmin trees of q(a,D): min extra cells over
     ALL networks M superset of M_T with D(M,a) = D (exhaustive).

Outputs: experiments/eval/intermediate_pilot/tree_hypothesis.jsonl
         experiments/eval/intermediate_pilot/tree_report.md
"""
from __future__ import annotations

import json
import time
from fractions import Fraction
from pathlib import Path

from fronts.cellmap.model import (
    F, ceil_fraction, evaluate_rows, tree_to_rows,
)
from fronts.cellmap import all_networks
from fronts.classify import classify

from intermediate_pilot import pilot_profiles  # same dir

OUT = Path(__file__).parent / "intermediate_pilot"
OUT.mkdir(exist_ok=True)

# ------------------------------------------------------------------ trees

def gen_trees(lo: int, hi: int):
    """All ordered full binary trees over leaves lo..hi.
    Representation: (split_k, left, right); leaf == None."""
    if lo == hi:
        return [None]
    out = []
    for k in range(lo + 1, hi + 1):
        for left in gen_trees(lo, k - 1):
            for right in gen_trees(k, hi):
                out.append((k, left, right))
    return out


def tree_cells(t, lo, hi):
    if t is None:
        return frozenset()
    k, left, right = t
    return tree_cells(left, lo, k - 1) | tree_cells(right, k, hi) \
        | frozenset({(lo, hi)})


def tree_level(t, a, lo, hi):
    if t is None:
        return a[lo]
    k, left, right = t
    return 1 + max(tree_level(left, a, lo, k - 1),
                   tree_level(right, a, k, hi))


def left_depth(t):
    """d_T(0): number of internal nodes above leaf 0."""
    d = 0
    while t is not None:
        t = t[1]          # always descend left
        d += 1
    return d


def canonical_rows(t, n):
    cells = tree_cells(t, 0, n - 1)
    per_row = [set() for _ in range(n)]
    for u, v in cells:
        per_row[v].add((u, v))
    return tree_to_rows(n, per_row), cells


def cellmask(cells, n):
    bit = {v * n + u for u, v in cells}
    m = 0
    for b in bit:
        m |= 1 << b
    return m


# ------------------------------------------------------------------ main

def analyze_profile(name, a, trees_by_n):
    """Per-profile tree-hypothesis records (see module docstring)."""
    a = tuple(F(x) for x in a)
    n = len(a)
    zm = classify(a)
    lattice = zm.equality_lattice
    if n not in trees_by_n:
        trees_by_n[n] = gen_trees(0, n - 1)

    # exhaustive network data: (mask, cost, delay)
    nets = []
    by_delay = {}
    for rows in all_networks(n):
        cost, outputs, _ = evaluate_rows(list(rows), a)
        d = max(outputs)
        cells = frozenset((y, x) for x, r in enumerate(rows)
                          for y in range(x + 1) if (r >> y) & 1)
        nets.append((cellmask(cells, n), cost, d))
        by_delay.setdefault(d, []).append(cost)

    spec = set(zm.delays)
    candidates = set()
    for d_lo, d_hi in zip(lattice, lattice[1:]):
        for v in range(n):
            for k in range(0, n):
                d = a[v] + k
                if d_lo < d < d_hi:
                    candidates.add(d)

    replay_bad = 0
    tree_data = []
    for t in trees_by_n[n]:
        dT = tree_level(t, a, 0, n - 1)
        d0 = left_depth(t)
        bT = 2 * n - 2 - d0
        rows, cells = canonical_rows(t, n)
        cost, outputs, _ = evaluate_rows(rows, a)
        eT = max(outputs)
        if cost != bT or outputs[n - 1] != dT:
            replay_bad += 1
        tree_data.append((dT, d0, bT, eT, cellmask(cells, n)))

    reports = []
    for D in sorted(candidates):
        tD = [td for td in tree_data if td[0] == D]
        tDeq = [td for td in tD if td[3] == D]
        b_D = min((td[2] for td in tDeq), default=None)
        reachable = D in spec
        s_eq = min(by_delay[D]) if reachable else None

        better_killed = [td for td in tD
                         if s_eq is not None and td[2] < s_eq
                         and td[3] > D]
        q_old = min((td[2] + ceil_fraction(td[3] - D) for td in tD),
                    default=None)
        gammas = []
        for td in tD:
            if q_old is not None and td[2] + ceil_fraction(td[3] - D) \
                    == q_old and td[3] > D:
                base = td[4]
                best_extra = None
                for mask, cost, d in nets:
                    if d == D and (mask & base) == base:
                        extra = cost - td[2]
                        if best_extra is None or extra < best_extra:
                            best_extra = extra
                gammas.append({"B_T": td[2], "E_T": str(td[3]),
                               "gamma": best_extra})
        reports.append({
            "profile": name, "n": n, "D": str(D),
            "reachable": reachable, "s_eq": s_eq, "b_D": b_D,
            "n_T_D": len(tD), "n_T_D_eq": len(tDeq),
            "q_old": q_old,
            "r": (s_eq - (zm.c_max - int(D - zm.d_eq)))
            if reachable else None,
            "x": str(D - (zm.d_eq + int(D - zm.d_eq))),
            "counter1_empty_TDeq_on_reachable":
                reachable and not tDeq,
            "counter2_bD_neq_s": (s_eq is not None and b_D is not None
                                  and b_D != s_eq),
            "killed_better_trees": [
                {"B_T": td[2], "E_T": str(td[3])}
                for td in better_killed],
            "gammas_argmin_q_old": gammas,
            "replay_bad": replay_bad,
        })
    return reports, len(candidates)


def main():
    t_start = time.time()
    trees_by_n = {}
    reports = []
    for name, a in pilot_profiles():
        recs, ncand = analyze_profile(name, a, trees_by_n)
        reports.extend(recs)
        print(f"{name}: candidates={ncand} "
              f"(reachable: {sum(1 for r in recs if r['reachable'])})",
              flush=True)
    write_report(reports, t_start, OUT / "tree_hypothesis.jsonl",
                 OUT / "tree_report.md")


def write_report(reports, t_start, jsonl_path, md_path):
    c1 = [r for r in reports if r["counter1_empty_TDeq_on_reachable"]]
    c2 = [r for r in reports if r["counter2_bD_neq_s"]]
    c3 = [r for r in reports if r["killed_better_trees"]]
    qgap = [r for r in reports if r["reachable"] and r["q_old"] is not None
            and r["s_eq"] is not None and r["q_old"] != r["s_eq"]]
    reach = [r for r in reports if r["reachable"]]

    lines = [
        "# Сильная древесная гипотеза: s_=(D) = b_D перебором всех деревьев",
        "",
        f"Кандидатов всего: {len(reports)} "
        f"(достижимых: {len(reach)}), профилей: "
        f"{len(set(r['profile'] for r in reports))}. "
        f"Время: {time.time() - t_start:.0f} с.",
        "",
        f"- replay-расхождений (cost != B_T или last != D_T): "
        f"{sum(1 for r in reports if r['replay_bad'])}",
        f"- **(1) достижимая D с пустым T_D^=:** {len(c1)}",
        f"- **(2) b_D != s_=(D):** {len(c2)}",
        f"- **(3) деревья с D_T=D, B_T<s_=(D), E_T>D:** "
        f"{sum(len(r['killed_better_trees']) for r in c3)} "
        f"в {len(c3)} точках",
        f"- **(4) старая цена q(a,D) != s_=(D):** {len(qgap)} точек",
        "",
        "## Точки, где старая формула не сходится (q_old vs s_=)", "",
    ]
    for r in qgap[:20]:
        lines.append(
            f"- {r['profile']} D={r['D']}: q_old={r['q_old']} "
            f"s_={r['s_eq']} b_D={r['b_D']} "
            f"|T_D|={r['n_T_D']} |T_D^=|={r['n_T_D_eq']}")
    lines += ["", "## Гаммы деревьев-argmin старой формулы (проверка 5)", ""]
    for r in reports:
        for g in r["gammas_argmin_q_old"]:
            lines.append(f"- {r['profile']} D={r['D']}: B_T={g['B_T']} "
                         f"E_T={g['E_T']} -> gamma={g['gamma']} "
                         f"(s_={r['s_eq']})")
    lines += ["", "Распределение r по достижимым точкам:", ""]
    from collections import Counter
    lines.append(json.dumps(dict(sorted(
        Counter(r["r"] for r in reach).items())), ensure_ascii=False))
    (md_path).write_text("\n".join(lines) + "\n")
    with open(jsonl_path, "w") as fh:
        for r in reports:
            fh.write(json.dumps(r) + "\n")
    print("\n".join(lines[:20]))


if __name__ == "__main__":
    main()
