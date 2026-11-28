"""Realized + admissible triples with the generalized bound beta(v,x,d).

Theorist (2026-11-28): for a network M where output x has a critical
tagged leaf v at depth d in T_x(M):

    v = x:  cells(M) >= N + d - 2
    v >= 1: cells(M) >= max(N + x - d - v, N + v + d - x - 2)
    v = 0:  cells(M) >= N - 1 + x - d

beta(v,x,d) = the corresponding right-hand side.

Per reachable intermediate point (157 dataset points):
1. admissible triples (from tagged_triples.jsonl) augmented with beta;
   coverage check max_beta >= q.
2. REALIZED triples: for every optimal net, all critical paths at
   level D starting at tagged leaves, with beta; per-net max beta.
   Coverage condition: every optimal M has max_beta(realized) >= q
   (this would give s_= >= q without (C) and (L)).

Output: intermediate_pilot/realized_beta.jsonl + realized_beta_report.md
"""
from __future__ import annotations

import json
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")

from fronts.cellmap.model import evaluate_rows
from fronts.cellmap import all_networks
from realized_triples import PROFS, crit_paths

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")


def beta(v, x, d, n):
    if v == x:
        return n + d - 2
    if v == 0:
        return n - 1 + x - d
    return max(n + x - d - v, n + v + d - x - 2)


def main():
    t0 = time.time()
    triples = {json.loads(l)["profile"] + "|" + json.loads(l)["D"]:
               json.loads(l) for l in open(OUT / "tagged_triples.jsonl")}
    recs = [json.loads(l) for l in open(OUT / "zonal_certificates.jsonl")]
    out = []
    for r in recs:
        a = PROFS[r["profile"]]
        n = r["n"]
        D = Fraction(r["D"])
        s_eq = r["s_eq"]
        q = r["q"]

        # 1) admissible triples with beta
        key = r["profile"] + "|" + r["D"]
        adm = triples[key]
        adm_betas = [beta(t["v"], t["x"], t["d"], n) for t in adm["triples"]]
        max_beta_adm = max(adm_betas, default=None)

        # 2) realized triples of optimal nets
        by_cost = {}
        for rows in all_networks(n):
            cost, outputs, levels = evaluate_rows(list(rows), a)
            if max(outputs) == D:
                by_cost.setdefault(cost, []).append((rows, outputs, levels))
        realized = []
        if s_eq in by_cost:
            tagged = {v for v in range(n)
                      if (D - a[v]).denominator == 1}
            for rows, outputs, levels in by_cost[s_eq]:
                paths = crit_paths(rows, levels, n)
                for x in range(n):
                    if outputs[x] != D:
                        continue
                    for p in paths[x]:
                        leaf = p[-1][0]
                        if leaf not in tagged:
                            continue
                        d = len(p) - 1   # без диагональной leaf-ячейки:
                        # d = число комбинирующих ячеек = H - b_leaf
                        realized.append({
                            "v": leaf, "x": x, "d": d,
                            "beta": beta(leaf, x, d, n),
                        })
        max_beta_real = max((t["beta"] for t in realized), default=None)
        rec = {
            "profile": r["profile"], "D": r["D"], "n": n,
            "s_eq": s_eq, "q": q,
            "max_beta_admissible": max_beta_adm,
            "adm_coverage_ok": max_beta_adm is not None and max_beta_adm >= q,
            "n_realized": len(realized),
            "max_beta_realized": max_beta_real,
            "real_coverage_ok": max_beta_real is not None and max_beta_real >= q,
            "beta_bound_ok": all(t["beta"] <= s_eq for t in realized),
            "realized": realized,
        }
        out.append(rec)
        print(f"{r['profile']} D={r['D']}: adm={max_beta_adm} "
              f"real={max_beta_real} q={q} ({time.time()-t0:.0f}s)", flush=True)

    with open(OUT / "realized_beta.jsonl", "w") as fh:
        for o in out:
            fh.write(json.dumps(o) + "\n")

    N = len(out)
    bad_bound = [o for o in out if not o["beta_bound_ok"]]
    adm_cov = [o for o in out if o["adm_coverage_ok"]]
    real_cov = [o for o in out if o["real_coverage_ok"]]
    real_uncov = [o for o in out if not o["real_coverage_ok"]]
    lines = [
        "# Обобщённая граница beta(v,x,d): допустимые и реализованные тройки",
        "",
        f"Точек: {N}.",
        "",
        f"- граница на реализованных путях (beta <= s_=): "
        f"{N - len(bad_bound)}/{N}; нарушения:",
    ]
    for o in bad_bound[:10]:
        viol = [t for t in o["realized"] if t["beta"] > o["s_eq"]]
        lines.append(f"  {o['profile']} D={o['D']} s_={o['s_eq']}: "
                     f"{[(t['v'], t['x'], t['d'], t['beta']) for t in viol]}")
    lines += [
        "",
        f"- покрытие по ДОПУСТИМЫМ тройкам (max beta >= q): "
        f"{len(adm_cov)}/{N}",
        f"- покрытие по РЕАЛИЗОВАННЫМ тройкам (max beta >= q): "
        f"{len(real_cov)}/{N}",
        "",
        "## Точки без реализованного покрытия (max beta < q): "
        f"{len(real_uncov)}",
    ]
    for o in real_uncov:
        lines.append(f"- {o['profile']} D={o['D']} n={o['n']}: "
                     f"max_beta_real={o['max_beta_realized']} q={o['q']} "
                     f"s_={o['s_eq']} realized={o['n_realized']}")
    (OUT / "realized_beta_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
