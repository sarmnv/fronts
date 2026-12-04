"""Выгрузка сертификатов нормализации для (SlideNorm):
- 24 плато-задачи (два exact 1-обмена, профиль p_H = q+1 -> q+1 -> q);
- 11 неделимых парных задач (нет exact 1-обменного пути; все
  одношаговые промежуточные сети обоих порядков не exact — с их
  задержками).

Для каждой задачи: полные CellMap сетей пути, последние деревья,
p_H каждого шага, ячейки обменов.

Run: .venv/bin/python -u experiments/eval/dr_slidenorm_certs.py
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import dr_core as dr

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")


def cells(rows, n):
    return frozenset((x, y) for x, r in enumerate(rows)
                     for y in range(x + 1) if (r >> y) & 1)


def rows_of(cellset, n):
    rows = [0] * n
    for x, y in cellset:
        rows[x] |= 1 << y
    return tuple(rows)


def main():
    t0 = time.time()
    plateau = []
    indivisible = []
    for src in ("dr_some_min_atlas.json", "dr_some_min_atlas_targeted.json"):
        atlas = json.load(open(OUT / src))
        for a in atlas:
            b = tuple(a["b"]); H = a["H"]; v = a["v"]; n = len(b)
            q = a["q"]; s = a["s_tagged"]
            o = dr.ProfileOracle(b)
            bplus = tuple(x + (1 if i == v else 0) for i, x in enumerate(b))
            delays = o.net_delays()
            opt = [(rows, ltm)
                   for (cost, rows, cmask, ltm), d in zip(o.wd.nets, delays)
                   if cost == s and d <= H
                   and max(dr.eval_int(rows, bplus)[1]) == H + 1]

            def tree_info(ltm):
                tr = next(tr for tr in o.wd.trees if tr[5] == ltm)
                ot = dr.eval_int(tr[2], b)[1]
                return {"depths": list(tr[1]), "B": tr[4],
                        "K": max(ot) - H, "p_H": tr[4] + max(0, max(ot) - H)}

            mrows = tuple(int(h, 16) for h in a["min_net"]["rows"])
            orows = tuple(int(h, 16) for h in a["out_net"]["rows"])
            im = next(i for i, (r, l) in enumerate(opt) if r == mrows)
            io = next(i for i, (r, l) in enumerate(opt) if r == orows)
            adj = {i: [] for i in range(len(opt))}
            for i in range(len(opt)):
                ci = cells(opt[i][0], n)
                for j in range(i + 1, len(opt)):
                    if len(ci ^ cells(opt[j][0], n)) == 2:
                        adj[i].append(j)
                        adj[j].append(i)
            prev = {io: None}
            dq = deque([io])
            while dq:
                u = dq.popleft()
                if u == im:
                    break
                for w in adj[u]:
                    if w not in prev:
                        prev[w] = u
                        dq.append(w)
            base = {"b": list(b), "H": H, "v": v, "q": q, "s_tagged": s}
            if im in prev:
                path = []
                u = im
                while u is not None:
                    path.append(u)
                    u = prev[u]
                path.reverse()
                if len(path) - 1 != 2:
                    continue
                steps = []
                for k, i in enumerate(path):
                    rows, ltm = opt[i]
                    step = {"rows": [hex(r) for r in rows],
                            "last_tree": tree_info(ltm)}
                    if k:
                        d = cells(opt[path[k - 1]][0], n) ^ cells(rows, n)
                        rem = sorted(cells(opt[path[k - 1]][0], n)
                                     - cells(rows, n))
                        add = sorted(cells(rows, n)
                                     - cells(opt[path[k - 1]][0], n))
                        step["exchange"] = {"removed": [list(c) for c in rem],
                                            "added": [list(c) for c in add]}
                    steps.append(step)
                plateau.append({**base, "steps": steps})
            else:
                # неделимый: проверить все одношаговые промежуточные
                cm, co = cells(mrows, n), cells(orows, n)
                rem = sorted(co - cm)
                add = sorted(cm - co)
                inter = []
                for rs in rem:
                    for ad in add:
                        mid = set(co) - {rs} | {ad}
                        rows = rows_of(mid, n)
                        try:
                            d1 = max(dr.eval_int(rows, b)[1])
                            d2 = max(dr.eval_int(rows, bplus)[1])
                            cost = sum(r.bit_count() - 1 for r in rows)
                            exact = (d1 <= H and d2 == H + 1 and cost == s)
                        except Exception:
                            d1 = d2 = cost = None
                            exact = False
                        inter.append({
                            "removed": list(rs), "added": list(ad),
                            "D_b": d1, "D_bplus": d2, "cost": cost,
                            "exact": exact})
                assert not any(x["exact"] for x in inter)
                indivisible.append({
                    **base,
                    "out_net": {"rows": [hex(r) for r in orows],
                                "last_tree": tree_info(
                                    next(l for r, l in opt if r == orows))},
                    "min_net": {"rows": [hex(r) for r in mrows],
                                "last_tree": tree_info(
                                    next(l for r, l in opt if r == mrows))},
                    "one_swap_intermediates": inter,
                    "n_optimal": len(opt)})

    out = {"plateau_2step": plateau, "indivisible_paired": indivisible}
    (OUT / "dr_slidenorm_certs.json").write_text(json.dumps(out, indent=1))

    lines = ["# Сертификаты (SlideNorm): плато-пути и неделимые пары", "",
             f"## Плато-пути (p_H: q+1 -> q+1 -> q): {len(plateau)}", ""]
    for x in plateau:
        lines.append(f"### b={x['b']} H={x['H']} v={x['v']} q={x['q']} "
                     f"s^=={x['s_tagged']}")
        for k, st in enumerate(x["steps"]):
            t = st["last_tree"]
            exch = (f" обмен -{st['exchange']['removed']}"
                    f"+{st['exchange']['added']}" if "exchange" in st else "")
            lines.append(f"- шаг {k}: d_T={t['depths']} B={t['B']} "
                         f"K={t['K']} p_H={t['p_H']}{exch}")
            lines.append(f"  rows {[h for h in st['rows']]}")
        lines.append("")
    lines += [f"## Неделимые парные обмены: {len(indivisible)}", ""]
    for x in indivisible:
        lines.append(f"### b={x['b']} H={x['H']} v={x['v']} q={x['q']} "
                     f"s^=={x['s_tagged']} (оптимумов: {x['n_optimal']})")
        for side in ("out_net", "min_net"):
            t = x[side]["last_tree"]
            lines.append(f"- {side}: d_T={t['depths']} p_H={t['p_H']} "
                         f"rows {x[side]['rows']}")
        for it in x["one_swap_intermediates"]:
            lines.append(f"  промежуточная -{it['removed']}"
                         f"+{it['added']}: D(b)={it['D_b']} "
                         f"D(b+)={it['D_bplus']} cost={it['cost']} "
                         f"exact={it['exact']}")
        lines.append("")
    (OUT / "dr_slidenorm_certs.md").write_text("\n".join(lines))
    print(f"плато: {len(plateau)}, неделимых: {len(indivisible)}, "
          f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
