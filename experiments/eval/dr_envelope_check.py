"""Проверка envelope-леммы (теоретик, 2026-12-03).

Для листа u:  D_M(u) = max_{x>=u} d_{M,[x]}(u),  E_M = max_u(b_u+D_M(u)).
d_{M,[x]}(u) — глубина листа u в последнем дереве выхода x сети M.

Утверждение: во всех tree-preserving одноячеечных вставках каждое
D(u) меняется только на -1, 0, +1 (префиксные глубины при этом могут
меняться сильнее).  Полный перебор всех валидных M и всех вставок,
сохраняющих последнее дерево, для N<=7 (N=8 — отдельно).

Run: .venv/bin/python -u experiments/eval/dr_envelope_check.py [NMAX]
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")

import dr_core as dr
from fronts.cellmap.model import valid_row
from dr_locked_shared_scan import last_tree_upto

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")


def cells_of(rows, n):
    return frozenset((y, x) for x, r in enumerate(rows)
                     for y in range(x + 1) if (r >> y) & 1)


def prefix_depths(cells, x, n):
    """d_{M,[x]}(u) для u=0..x по последнему дереву выхода x."""
    ltm = last_tree_upto(cells, x, n)
    d = [0] * (x + 1)
    m = ltm
    while m:
        bit = m & -m
        idx = bit.bit_length() - 1
        v, u = divmod(idx, n)          # ячейка (u, v) = вершина [u, v]
        for w in range(u, v + 1):
            d[w] += 1
        m ^= bit
    return d


def envelope(rows, n):
    """(D[u], max_prefix_change_helper): envelope D_M(u)."""
    cells = cells_of(rows, n)
    D = [0] * n
    for x in range(n):
        d = prefix_depths(cells, x, n)
        for u in range(x + 1):
            if d[u] > D[u]:
                D[u] = d[u]
    return D


def scan_width(n, stats, examples):
    wd = dr.width_data(n)
    nets = wd.nets
    t0 = time.time()
    n_ins = 0
    for idx, (cost, rows, cmask, ltm) in enumerate(nets):
        D_M = envelope(rows, n)
        for x in range(1, n):
            for y in range(1, x):
                if (rows[x] >> y) & 1:
                    continue
                new = list(rows)
                new[x] |= 1 << y
                new = tuple(new)
                if not valid_row(new, x, new[x]):
                    continue
                cells2 = cells_of(new, n)
                if dr.last_tree_mask(cells2, n) != ltm:
                    continue
                # tree-preserving вставка
                n_ins += 1
                stats["insertions"] += 1
                D_M2 = envelope(new, n)
                for u in range(n):
                    dd = D_M2[u] - D_M[u]
                    stats[f"dEnv_{dd:+d}"] += 1
                    if abs(dd) > 1:
                        stats["ENVELOPE_FAIL"] += 1
                        if len(examples) < 20:
                            examples.append({
                                "n": n, "rows": [hex(r) for r in rows],
                                "cell": [x, y], "u": u,
                                "D_before": D_M, "D_after": D_M2})
                # максимальное изменение префиксной глубины
                cells1 = cells_of(rows, n)
                for xx in range(x, n):
                    d1 = prefix_depths(cells1, xx, n)
                    d2 = prefix_depths(cells2, xx, n)
                    for u in range(xx + 1):
                        stats["max_prefix_change"] = max(
                            stats["max_prefix_change"],
                            abs(d2[u] - d1[u]))
        if (idx + 1) % 2000 == 0:
            print(f"  N={n}: {idx + 1}/{len(nets)} nets, "
                  f"{n_ins} insertions, {time.time() - t0:.0f}s",
                  flush=True)
    stats["nets"] = len(nets)
    print(f"N={n}: nets={len(nets)} insertions={n_ins} "
          f"({time.time() - t0:.0f}s)", flush=True)
    return n_ins


def main():
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    stats = Counter()
    stats["max_prefix_change"] = 0
    examples = []
    per_n = {}
    for n in range(4, nmax + 1):
        sn = Counter()
        sn["max_prefix_change"] = 0
        scan_width(n, sn, examples)
        per_n[n] = dict(sn)
        for k, v in sn.items():
            if k == "max_prefix_change":
                stats[k] = max(stats[k], v)
            else:
                stats[k] += v
    out = {"per_n": per_n, "total": dict(stats), "fail_examples": examples}
    (OUT / "dr_envelope_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
