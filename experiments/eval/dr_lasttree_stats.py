"""Статистика последних деревьев оптимальных tagged-сетей для всех
незональных (Delta>0) задач сетевого корпуса (запрос теоретика
2026-12-02, без новых широких сканов).

Для каждой задачи (b,H,v) с Delta>0 из dr_db_delta.jsonl:
  - оптимальные tagged exact-сети (TB: D(M,b)<=H, D(M,b+)=H+1,
    min cost == s^=);
  - класс задачи:
      ALL_MIN  — последнее дерево каждой оптимальной сети есть
                 q_{{v}}-минимизатор;
      SOME_MIN — есть оптимальные сети обоих типов;
      NO_MIN   — ни одна оптимальная сеть не имеет минимизаторного
                 последнего дерева (оптимум вне ремонтов минимизаторов).

Run: .venv/bin/python -u experiments/eval/dr_lasttree_stats.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import dr_core as dr

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")


def main():
    t0 = time.time()
    tasks = defaultdict(list)
    if len(sys.argv) > 1:
        # режим списка задач: argv[1] = json [[b,H,v],...], argv[2] = суффикс
        for b, H, v in json.load(open(sys.argv[1])):
            tasks[(tuple(b), v)].append((H, None))
        suffix = sys.argv[2]
    else:
        for l in open(OUT / "dr_db_delta.jsonl"):
            r = json.loads(l)
            if r["Delta"] > 0:
                tasks[(tuple(r["b"]), r["v"])].append((r["H"], r["q"]))
        suffix = ""

    stats = {"ALL_MIN": 0, "SOME_MIN": 0, "NO_MIN": 0}
    fh = open(OUT / f"dr_lasttree{suffix}.jsonl", "w")
    ndone = 0
    for (b, v), hs in sorted(tasks.items()):
        o = dr.ProfileOracle(b)
        bplus = tuple(x + (1 if i == v else 0) for i, x in enumerate(b))
        delays = o.net_delays()
        dplus = [max(dr.eval_int(rows, bplus)[1])
                 for _, rows, _, _ in o.wd.nets]
        # bucket по d+ : H = d+ - 1
        by_h = defaultdict(list)
        for (cost, rows, cmask, ltm), d, dp in zip(o.wd.nets, delays, dplus):
            H = dp - 1
            if d <= H:
                by_h[H].append((cost, ltm))
        min_masks_cache = {}
        for H, q in sorted(set(hs)):
            cands = by_h.get(H, [])
            if not cands:
                continue
            best = min(c for c, _ in cands)
            ltms = {ltm for c, ltm in cands if c == best}
            if H not in min_masks_cache:
                mins, _ = o.minimizers(H, v)
                min_masks_cache[H] = {tr[5] for tr in o.wd.trees
                                      if tuple(tr[2]) in
                                      {tuple(m.rows) for m in mins}}
            mm = min_masks_cache[H]
            n_min = sum(1 for ltm in ltms if ltm in mm)
            cls = ("ALL_MIN" if n_min == len(ltms)
                   else "NO_MIN" if n_min == 0 else "SOME_MIN")
            stats[cls] += 1
            fh.write(json.dumps({
                "b": list(b), "H": H, "v": v, "s_tagged": best,
                "n_optimal_lasttrees": len(ltms),
                "n_minimizer_lasttrees": n_min, "class": cls,
                "nonmin_lasttree_depths": [
                    list(next(tr[1] for tr in o.wd.trees if tr[5] == ltm))
                    for ltm in ltms if ltm not in mm][:4],
            }) + "\n")
        ndone += 1
        if ndone % 100 == 0:
            fh.flush()
            print(f"{ndone}/{len(tasks)} (b,v), {time.time()-t0:.0f}s",
                  flush=True)
    fh.close()
    total = sum(stats.values())
    print(f"\nзадач: {total}")
    for k, v in stats.items():
        print(f"  {k}: {v} ({100*v/total:.1f}%)")
    print(f"время {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
