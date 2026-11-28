"""Pilot study of intermediate equality-zone points (per the theorist's plan).

For small N (6, 7, and a few 8) ALL valid networks are enumerated, so for
every intermediate point D we obtain:

- exact equality size s_=(D) = min cells among networks with D(M,a) == D
  (no oracle needed -- full enumeration IS the exact method);
- ALL optimal networks (cost == s_=(D), delay == D), each with:
    * output level vector, critical outputs, last output level o_{N-1},
      gap g = D - o_{N-1}, last-output criticality flag;
    * last-tree T (cells of the top combination of output N-1),
      d_T(0), canonical base M_T, E_T = D(M_T,a), coarse price p_D(T);
    * containment of the canonical base and exact augmentation margin;
- comparison with the lattice witnesses M_j, M_{j+1}: cell-set symmetric
  difference, per-row overlap;
- verdicts on the hypotheses:
    H1: r == 0  => last output critical in every optimal net
    H2: r >  0  => last output non-critical in every optimal net
    H3: last output critical => some optimal net is a minimal-cell
        augmentation of its canonical base
    H4: r == 0  => some optimal net differs from M_j by a small
        (local) cell rewiring
    H5: r <= N - 3

Outputs (experiments/eval/intermediate_pilot/):
    pilot_points.jsonl -- one record per intermediate point
    pilot_report.md    -- summary, hypothesis verdicts, minimal counterexamples
"""
from __future__ import annotations

import json
import random
from fractions import Fraction
from pathlib import Path

from fronts.cellmap.model import (
    F, ceil_fraction, evaluate_rows, network_delay, tree_to_rows,
)
from fronts.cellmap import all_networks
from fronts.classify import classify
from fronts.build import equality_front

OUT = Path(__file__).parent / "intermediate_pilot"
OUT.mkdir(exist_ok=True)

DENOMS = (2, 3, 4, 6)


# ----------------------------------------------------------------- profiles

def rand_profile(rng, n, shape):
    base = [rng.randint(0, 20) for _ in range(n)]
    if shape == "head":
        base.sort(reverse=True)
    elif shape == "late":
        base.sort()
    elif shape == "bell":
        c = (n - 1) / 2
        base = [int(20 * (1 - abs(i - c) / c)) if c else 10
                for i in range(n)]
    out = []
    for v in base:
        d = rng.choice(DENOMS)
        out.append(Fraction(v * d + rng.randint(0, d - 1), d))
    return tuple(out)


def pilot_profiles():
    profs = [
        ("known_half", (F("1/2"), F(0), F(0), F(1), F("1/3"), F(0))),
        ("known_q_counter", (F(25), F(8), F(25), F(20), F(22), F(24))),
    ]
    rng = random.Random(20261128)
    for i, shape in enumerate(["unif", "head", "bell", "rand", "late", "rand"]):
        profs.append((f"n6_{shape}{i}", rand_profile(rng, 6, shape)))
    for i, shape in enumerate(["unif", "head", "bell", "rand", "late",
                               "rand", "head", "bell"]):
        profs.append((f"n7_{shape}{i}", rand_profile(rng, 7, shape)))
    for i, shape in enumerate(["rand", "head", "bell"]):
        profs.append((f"n8_{shape}{i}", rand_profile(rng, 8, shape)))
    return profs


# ------------------------------------------------------------- network tools

def cells_of(rows):
    return frozenset((y, x) for x, r in enumerate(rows)
                     for y in range(x + 1) if (r >> y) & 1)


def last_tree(rows, n):
    """Cells (u, v), u < v, of the top combination of output n-1."""
    cells = set()

    def rec(x, y):
        srcs = [s for s in range(x + 1) if (rows[x] >> s) & 1 and s >= y]
        for i in range(len(srcs) - 1):
            yi, z = srcs[i], srcs[i + 1]
            cells.add((yi, x))
            if z - 1 > yi:
                rec(z - 1, yi)

    rec(n - 1, 0)
    return cells


def canonical_from_tree(tcells, n):
    per_row = [set() for _ in range(n)]
    for u, v in tcells:
        per_row[v].add((u, v))
    return tree_to_rows(n, per_row)


# -------------------------------------------------------------------- pilot

def analyze_profile(name, a):
    n = len(a)
    zm = classify(a)
    nets = all_networks(n)
    # evaluate everything once
    ev = []
    for rows in nets:
        cost, outputs, _ = evaluate_rows(list(rows), a)
        ev.append((rows, cost, max(outputs), tuple(outputs)))
    enum_delays = {d for _, _, d, _ in ev}
    spec_match = enum_delays == set(zm.delays)

    by_delay = {}
    for rows, cost, d, outputs in ev:
        by_delay.setdefault(d, []).append((rows, cost, outputs))

    lattice = zm.equality_lattice
    lat_wit = equality_front(a)          # M_j, replayed
    lat_rows = {pt.D: list(pt.witness) for pt in lat_wit}
    lat_cells = {d: cells_of(r) for d, r in lat_rows.items()}

    points = []
    for D in zm.of_zone("intermediate"):
        j = int(D - zm.d_eq)             # D = D_j + x, x in (0, 1)
        Dj = zm.d_eq + j
        x = D - Dj
        C = zm.c_max - j
        cands = by_delay[D]
        s_eq = min(c for _, c, _ in cands)
        r = s_eq - C
        opt = [(rows, outputs) for rows, c, outputs in cands if c == s_eq]

        feats = []
        n_crit = 0
        base_opt = 0
        for rows, outputs in opt:
            crit = {i for i, o in enumerate(outputs) if o == D}
            o_last = outputs[n - 1]
            last_crit = o_last == D
            n_crit += last_crit
            tcells = last_tree(rows, n)
            dT0 = sum(1 for u, _ in tcells if u == 0)
            mT = canonical_from_tree(tcells, n)
            costT, outT, _ = evaluate_rows(mT, a)
            eT = max(outT)
            bT = costT
            pD = bT + ceil_fraction(eT - D)
            my_cells = cells_of(rows)
            has_base = cells_of(mT) <= my_cells
            base_opt += has_base and costT + (s_eq - bT) == s_eq and bT <= s_eq
            gamma_eq = s_eq - bT if has_base else None
            feats.append({
                "rows_hex": [hex(v) for v in rows],
                "outputs": [str(o) for o in outputs],
                "critical": sorted(crit),
                "o_last": str(o_last),
                "gap": str(D - o_last),
                "last_critical": last_crit,
                "dT0": dT0,
                "B_T": bT,
                "E_T": str(eT),
                "p_D": pD,
                "contains_base": has_base,
                "gamma_extra": gamma_eq,
            })

        # comparison with lattice witnesses M_j (and M_{j+1} if it exists)
        comp = {}
        for key, dd in (("M_j", Dj),
                        ("M_j1", Dj + 1 if (Dj + 1) in lat_cells else None)):
            if dd is None or dd not in lat_cells:
                continue
            lc = lat_cells[dd]
            best = None
            for rows, _ in opt:
                mc = cells_of(rows)
                sd = len(mc ^ lc)
                common_rows = sum(
                    1 for xx in range(n)
                    if {y for y, v in mc if v == xx} ==
                       {y for y, v in lc if v == xx})
                cur = (sd, -common_rows)
                if best is None or cur < best[0]:
                    best = (cur, rows)
            comp[key] = {"min_symdiff": best[0][0],
                         "max_common_rows": -best[0][1],
                         "n_rows": n}

        points.append({
            "profile": name, "n": n,
            "profile_vals": [str(v) for v in a],
            "D": str(D), "j": j, "x": str(x), "C": C,
            "s_eq": s_eq, "r": r,
            "n_opt": len(opt), "n_last_critical": n_crit,
            "n_contains_base": base_opt,
            "all_noncritical": n_crit == 0,
            "opt_features": feats,
            "lattice_compare": comp,
            "zones": {"d_eq": str(zm.d_eq), "d_ripple": str(zm.d_ripple),
                      "c_max": zm.c_max, "f": str(zm.f)},
        })
    return {
        "name": name, "n": n, "profile_vals": [str(v) for v in a],
        "spec_match": spec_match,
        "n_nets": len(nets),
        "n_intermediate": len(points),
        "lattice": [str(d) for d in lattice],
        "intermediate_points": points,
        "zone_counts": {z: len(zm.of_zone(z))
                        for z in ("deficiency", "equality",
                                  "intermediate", "tail")},
    }


def main():
    all_points = []
    profiles = []
    for name, a in pilot_profiles():
        rep = analyze_profile(name, a)
        profiles.append(rep)
        all_points.extend(rep["intermediate_points"])
        print(f"{name}: n={rep['n']} nets={rep['n_nets']} "
              f"spec_match={rep['spec_match']} "
              f"intermediate={rep['n_intermediate']} "
              f"zones={rep['zone_counts']}")

    with open(OUT / "pilot_points.jsonl", "w") as fh:
        for p in all_points:
            fh.write(json.dumps(p) + "\n")

    # ------------------------------------------------ hypothesis verdicts
    def verdict(hyp, ok_pts, bad_pts):
        return {"hypothesis": hyp, "confirmed": not bad_pts,
                "n_points": len(ok_pts) + len(bad_pts),
                "counterexamples": bad_pts[:4]}

    h1_bad = [p for p in all_points if p["r"] == 0
              and p["n_last_critical"] < p["n_opt"]]
    h1_ok = [p for p in all_points if p["r"] == 0
             and p["n_last_critical"] == p["n_opt"]]
    h2_bad = [p for p in all_points if p["r"] > 0 and p["n_last_critical"] > 0]
    h2_ok = [p for p in all_points if p["r"] > 0 and p["n_last_critical"] == 0]
    h3_bad = []
    h3_ok = []
    for p in all_points:
        crit_feats = [f for f in p["opt_features"] if f["last_critical"]]
        if not crit_feats:
            continue
        if any(f["contains_base"] for f in crit_feats):
            h3_ok.append(p)
        else:
            h3_bad.append(p)
    h4_bad = []
    h4_ok = []
    for p in all_points:
        if p["r"] != 0 or "M_j" not in p["lattice_compare"]:
            continue
        if p["lattice_compare"]["M_j"]["min_symdiff"] <= 4:
            h4_ok.append(p)
        else:
            h4_bad.append(p)
    h5_bad = [p for p in all_points if p["r"] > p["n"] - 3]
    h5_ok = [p for p in all_points if 0 <= p["r"] <= p["n"] - 3]

    def ref(p):
        return {"profile": p["profile"], "D": p["D"], "r": p["r"],
                "n": p["n"], "s_eq": p["s_eq"], "C": p["C"]}

    report = {
        "n_profiles": len(profiles),
        "n_intermediate_points": len(all_points),
        "spec_mismatches": [pr["name"] for pr in profiles
                            if not pr["spec_match"]],
        "r_distribution": {},
        "verdicts": [
            verdict("H1: r=0 => last output critical in ALL optimal nets",
                    h1_ok, [ref(p) for p in h1_bad]),
            verdict("H2: r>0 => last output non-critical in ALL optimal nets",
                    h2_ok, [ref(p) for p in h2_bad]),
            verdict("H3: critical last output => some optimal net is a "
                    "minimal-cell augmentation of its canonical base",
                    h3_ok, [ref(p) for p in h3_bad]),
            verdict("H4: r=0 => some optimal net differs from M_j by "
                    "<=4 cells (local rewiring)",
                    h4_ok, [ref(p) for p in h4_bad]),
            verdict("H5: r <= N-3", h5_ok, [ref(p) for p in h5_bad]),
        ],
    }
    from collections import Counter
    report["r_distribution"] = dict(
        sorted(Counter(p["r"] for p in all_points).items()))

    # --- finer structure -----------------------------------------------
    r_pos = [p for p in all_points if p["r"] > 0]
    breakdown = Counter()
    gamma_pos = Counter()
    for p in r_pos:
        k = p["n_last_critical"]
        breakdown["all_critical" if k == p["n_opt"]
                  else ("mixed" if k else "all_noncritical")] += 1
        gammas = {f["gamma_extra"] for f in p["opt_features"]
                  if f["last_critical"]}
        gamma_pos["base_optimal(gamma=0)" if 0 in gammas else
                  ("augmented" if gammas else "n/a")] += 1
    report["r_pos_breakdown"] = dict(breakdown)
    report["r_pos_gamma"] = dict(gamma_pos)

    sym = {"r=0": sorted(p["lattice_compare"]["M_j"]["min_symdiff"]
                         for p in all_points if p["r"] == 0
                         and "M_j" in p["lattice_compare"]),
           "r>0": sorted(p["lattice_compare"]["M_j"]["min_symdiff"]
                         for p in r_pos
                         if "M_j" in p["lattice_compare"])}
    report["symdiff_to_Mj"] = sym

    lines = ["# Пилот: промежуточные точки зоны равенства (N=6..8, полный "
             "перебор сетей)", "",
             f"Профилей: {report['n_profiles']}, промежуточных точек: "
             f"{report['n_intermediate_points']}.", "",
             "Спектр перебора совпал с битсетным спектром для всех профилей: "
             f"{not report['spec_mismatches']}.", "",
             "## Распределение r", "",
             "```", json.dumps(report["r_distribution"]), "```", "",
             "## Гипотезы", ""]
    for v in report["verdicts"]:
        lines.append(f"- **{v['hypothesis']}** — "
                     f"{'ПОДТВЕРЖДЕНА' if v['confirmed'] else 'ОПРОВЕРГНУТА'} "
                     f"({v['n_points']} точек)")
        for ce in v["counterexamples"]:
            lines.append(f"  - контрпример: {ce}")
    lines += ["", "## Точки с r>0: критичность последнего выхода", "",
              "```", json.dumps(report["r_pos_breakdown"],
                                ensure_ascii=False), "```", "",
              "Каноническая база критического дерева уже оптимальна "
              "(gamma=0) или нужна augmentation:", "",
              "```", json.dumps(report["r_pos_gamma"], ensure_ascii=False),
              "```", "",
              "## min |M △ M_j| по оптимальным сетям", "",
              "```", json.dumps(report["symdiff_to_Mj"]), "```", ""]
    # full dumps for minimal counterexamples of refuted hypotheses
    refuted = [v for v in report["verdicts"] if not v["confirmed"]]
    if refuted:
        lines += ["", "## Контрпримеры: полные данные оптимальных сетей", ""]
    for v in refuted:
        ce = v["counterexamples"][0]
        p = next(pp for pp in all_points
                 if pp["profile"] == ce["profile"] and pp["D"] == ce["D"])
        lines += [f"### {v['hypothesis']}", "",
                  f"профиль `{p['profile']}` = {p['profile_vals']}, "
                  f"D={p['D']}, j={p['j']}, x={p['x']}, C={p['C']}, "
                  f"s_eq={p['s_eq']}, r={p['r']}", "", "```json",
                  json.dumps(p["opt_features"], ensure_ascii=False, indent=1),
                  "```", ""]
    lines += ["## Профили", ""]
    for pr in profiles:
        lines.append(
            f"- `{pr['name']}` n={pr['n']} "
            f"intermediate={pr['n_intermediate']} zones={pr['zone_counts']} "
            f"lattice={pr['lattice'][:6]}{'...' if len(pr['lattice']) > 6 else ''}")
    (OUT / "pilot_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
