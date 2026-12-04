"""Зональный атлас collapse и выбора минимизатора (задание 2 теоретика).

Корпус: зональные (Delta=0) singleton-задачи драйверов A/B/C из
dr_search.  Содержательная задача: существует q-минимизатор с
S_T > K_T (иначе достаточно packed-ремонта).

Для каждой содержательной задачи:
  - число минимизаторов; min gamma; множество деревьев с gamma=K;
  - A_T = S_T - gamma(T) и S_T - K_T по каждому минимизатору;
  - явный ремонт лучшего дерева (min gamma, затем min S);
  - граф использования companion-ячеек: для каждой ячейки ремонта —
    множество строк, чьи выходы превышают H после её удаления
    (ячейка с >=2 строками = shared companion);
  - различия "хороших" (gamma=K) и "плохих" минимизаторов: глубины,
    выходы, позиции companion-портов.
Отдельно: минимальные по ширине примеры с несколькими минимизаторами,
где один требует gamma>K, а другой даёт gamma=K.

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_zone_collapse_atlas.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import dr_core as dr
from dr_search import h_window, perturb, N, OUT

JSONL = OUT / "dr_zone_collapse.jsonl"
REPORT = OUT / "dr_zone_collapse_report.md"


def corpus_profiles():
    seen = set()

    def add(b, Hs):
        b = tuple(b)
        for H in Hs:
            if (b, H) not in seen:
                seen.add((b, H))
                yield b, H

    for b in product((0, 1, 2), repeat=N):
        yield from add(b, h_window(b))
    seeds = [((0, h, h) + (0,) * (N - 3), h + 2) for h in range(1, 11)]
    seeds += [((1, 1, 1, 1, 3, 6), 9), ((0, 2, 2, 0, 0, 0), 4),
              ((0, 1, 8, 4, 7, 1, 7, 5), 12)]
    for b, H0 in seeds:
        yield from add(b, h_window(b))
        for bb in perturb(b):
            yield from add(bb, [H for H in (H0 - 1, H0, H0 + 1)
                                if dr.arrival_snir_C(bb, H) >= N - 1])
    for h in range(1, 9):
        for bb in ((0, h, h, h) + (0,) * (N - 4),
                   (0, h, h) + (0,) * (N - 4) + (1,),
                   (0, h, h) + (0,) * (N - 4) + (2,),
                   (0, h, h + 1) + (0,) * (N - 3),
                   (0, h, h - 1) + (0,) * (N - 3)):
            yield from add(bb, h_window(bb))


def companion_usage(o, m: dr.Minimizer, X, H):
    """Для каждой ячейки X: строки с выходом > H после её удаления из
    ремонта.  Возвращает {cell: [rows]}."""
    base_rows = list(m.rows)
    usage = {}
    full_rows = list(base_rows)
    for x, y in X:
        full_rows[x] |= 1 << y
    for cell in X:
        rows_wo = list(full_rows)
        rows_wo[cell[0]] &= ~(1 << cell[1])
        try:
            o_wo = dr.eval_int(tuple(rows_wo), o.b)[1]
        except Exception:
            usage[cell] = ["invalid"]
            continue
        excess = [x for x in range(o.n) if o_wo[x] > H]
        usage[cell] = excess
    return usage


def main():
    t0 = time.time()
    fh = open(JSONL, "w")
    stats = Counter()
    multi_examples = []
    prof_by_b = {}
    for b, H in corpus_profiles():
        if b not in prof_by_b:
            prof_by_b[b] = dr.ProfileOracle(b)
        o = prof_by_b[b]
        C = dr.arrival_snir_C(b, H)
        if C < o.n - 1:
            continue
        if o.Delta(H) != 0:
            continue
        outs = o.tree_outputs()
        for v in range(o.n):
            cand = []
            for (t, depths, rows, cmask, B, proper), ot in zip(
                    o.wd.trees, outs):
                if ot[-1] != H or b[v] + depths[v] != H:
                    continue
                E = max(ot)
                K = E - H
                S = sum(max(x - H, 0) for x in ot)
                cand.append((B + K, t, depths, rows, cmask, proper,
                             B, K, S, ot))
            if not cand:
                continue
            q = min(c[0] for c in cand)
            mins = [c for c in cand if c[0] == q]
            if not any(c[8] > c[7] for c in mins):   # все S == K: packed
                stats["packed_only"] += 1
                continue
            stats["substantive"] += 1
            recs = []
            for p, t, depths, rows, cmask, proper, B, K, S, ot in mins:
                g, repairs = o.gamma_and_repairs(cmask, H, proper)
                recs.append({
                    "depths": list(depths), "tree": dr.tree_str(t, 0, o.n - 1),
                    "rows": [hex(r) for r in rows],
                    "outputs": list(ot), "B": B, "K": K, "S": S,
                    "gamma": g, "A": (S - g) if g is not None else None,
                    "S_minus_K": S - K,
                    "repairs": [[list(x) for x in r] for r in repairs[:2]],
                })
            good = [r for r in recs if r["gamma"] == r["K"]]
            bad = [r for r in recs if r["gamma"] is not None
                   and r["gamma"] > r["K"]]
            if bad and good:
                stats["mixed"] += 1
                if len(multi_examples) < 40:
                    multi_examples.append({
                        "b": list(b), "H": H, "v": v, "q": q,
                        "n_min": len(mins),
                        "good": good, "bad": bad})
            # companion-граф лучшего дерева
            best = min(recs, key=lambda r: (r["gamma"] if r["gamma"]
                                            is not None else 99, r["S"]))
            usage = None
            if best["repairs"]:
                m_obj = next(m for m in
                             [dr.Minimizer(None, r["tree"], tuple(r["depths"]),
                                           tuple(int(h, 16) for h in r["rows"]),
                                           r["B"], r["K"], r["S"],
                                           tuple(r["outputs"]), r["gamma"],
                                           []) for r in recs]
                             if m.tree == best["tree"])
                X = [tuple(c) for c in best["repairs"][0]]
                usage = {str(c): u for c, u in
                         companion_usage(o, m_obj, X, H).items()}
            fh.write(json.dumps({
                "b": list(b), "H": H, "v": v, "q": q,
                "n_min": len(mins), "n_good": len(good),
                "minimizers": recs, "best_usage": usage}) + "\n")
        if stats["substantive"] % 200 == 0 and stats["substantive"]:
            fh.flush()
            print(f"{stats['substantive']} содержательных, "
                  f"{time.time()-t0:.0f}s", flush=True)
    fh.close()

    # агрегаты
    A_dist = Counter()
    shared = 0
    total_usage = 0
    for l in open(JSONL):
        r = json.loads(l)
        for m in r["minimizers"]:
            if m["A"] is not None:
                A_dist[m["A"]] += 1
        if r["best_usage"]:
            for cell, rows in r["best_usage"].items():
                total_usage += 1
                if isinstance(rows, list) and len(rows) >= 2:
                    shared += 1
    lines = [
        "# Зональный атлас collapse (Delta=0, N=7)",
        "",
        f"- зональных задач только с packed-минимизаторами: "
        f"{stats['packed_only']}",
        f"- содержательных (есть минимизатор с S>K): "
        f"{stats['substantive']}",
        f"- из них смешанных (good gamma=K и bad gamma>K): "
        f"{stats['mixed']}",
        f"- распределение A_T = S - gamma по минимизаторам: "
        f"{dict(sorted(A_dist.items()))}",
        f"- companion-ячеек лучших ремонтов: {total_usage}, "
        f"из них shared (>=2 строк): {shared}",
        "",
        "## Минимальные смешанные примеры (первые 10)",
        "",
    ]
    for ex in sorted(multi_examples, key=lambda e: (len(e["b"]),
                                                    sum(e["b"])))[:10]:
        lines.append(f"### b={ex['b']} H={ex['H']} v={ex['v']} q={ex['q']}")
        for g in ex["good"]:
            lines.append(f"- good: d={g['depths']} B={g['B']} K={g['K']} "
                         f"S={g['S']} gamma={g['gamma']} "
                         f"X={g['repairs'][0] if g['repairs'] else None}")
        for bd in ex["bad"]:
            lines.append(f"- bad:  d={bd['depths']} B={bd['B']} K={bd['K']} "
                         f"S={bd['S']} gamma={bd['gamma']}")
        lines.append("")
    REPORT.write_text("\n".join(lines))
    print("\n".join(lines[:20]), flush=True)
    print(f"время {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
