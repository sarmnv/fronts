"""Полные сертификаты 889 строгих одиночных diamond-обменов
(второе задание теоретика 2026-12-02).

Для каждой задачи атласа, где выбранные свидетели различаются ровно
одной заменой ячейки:
  - сети до/после (rows), последние деревья, p_H до/после;
  - заменяемые ячейки, их порты (same-row и companion) с координатами
    и уровнями для b и b+;
  - автоматическое выделение общего порта M и внешних L, R;
    проверка (DiaEq): max(M,L) == max(M,R) для b и b+;
  - полный diff внутренних портов L(x,y) между сетями для b и b+;
  - companion-проверка новой ячейки (наличие (z-1, y));
  - tagged-replay обеих сетей (глобальный (H,1)) и размер;
  - подтверждение p_H(after) < p_H(before).

Run: .venv/bin/python -u experiments/eval/dr_slidenorm_full.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import dr_core as dr
from dr_some_min_atlas import to_labeled, labeled_cells, labeled_depths

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")


def cells(rows, n):
    return frozenset((x, y) for x, r in enumerate(rows)
                     for y in range(x + 1) if (r >> y) & 1)


def levels_of(rows, b):
    n = len(b)
    levels = []
    for x, row in enumerate(rows):
        srcs = [y for y in range(x + 1) if (row >> y) & 1]
        cur = {x: b[x]}
        for k in range(len(srcs) - 2, -1, -1):
            y, ell = srcs[k], srcs[k + 1]
            cur[y] = 1 + max(cur[ell], levels[ell - 1][y])
        levels.append(cur)
    return levels


def tagged_outputs(rows, b, chi):
    n = len(b)
    levels = []
    for x, row in enumerate(rows):
        srcs = [y for y in range(x + 1) if (row >> y) & 1]
        cur = {x: (b[x], x in chi)}
        for k in range(len(srcs) - 2, -1, -1):
            y, ell = srcs[k], srcs[k + 1]
            m = max(cur[ell], levels[ell - 1][y])
            cur[y] = (m[0] + 1, m[1])
        levels.append(cur)
    return tuple(levels[x][0] for x in range(n))


def cell_ports(rows, lev, cell):
    """Порты ячейки (x,y): следующий источник z, same-row порт (x,z),
    companion-порт (z-1, y), их уровни и уровень ячейки."""
    x, y = cell
    srcs = [yy for yy in range(x + 1) if (rows[x] >> yy) & 1]
    z = min(s for s in srcs if s > y)
    a_coord = (x, z)
    b_coord = (z - 1, y)
    A = lev[x][z]
    B = lev[z - 1][y] if z - 1 >= 1 else None
    if z - 1 == 0:
        B = None  # строка 0 не имеет уровней; companion (0,y) невозможен
    level = 1 + max(A, B) if B is not None else None
    return {"z": z, "same_row_port": list(a_coord),
            "companion_port": list(b_coord),
            "A": A, "B": B, "cell_level": level}


def main():
    t0 = time.time()
    stats = Counter()
    fh = open(OUT / "dr_slidenorm_full.jsonl", "w")
    for src in ("dr_some_min_atlas.json", "dr_some_min_atlas_targeted.json"):
        atlas = json.load(open(OUT / src))
        for a in atlas:
            b = tuple(a["b"]); H = a["H"]; v = a["v"]; n = len(b)
            q = a["q"]; s = a["s_tagged"]
            bplus = tuple(x + (1 if i == v else 0) for i, x in enumerate(b))
            orows = tuple(int(h, 16) for h in a["out_net"]["rows"])
            mrows = tuple(int(h, 16) for h in a["min_net"]["rows"])
            co, cm = cells(orows, n), cells(mrows, n)
            if len(co ^ cm) != 2:
                continue
            rem = next(iter(co - cm))
            add = next(iter(cm - co))
            # p_H обеих сторон
            wd = dr.width_data(n)
            by_depths = {tuple(tr[1]): tr for tr in wd.trees}

            def ph(depths):
                tr = by_depths[tuple(depths)]
                ot = dr.eval_int(tr[2], b)[1]
                return tr[4] + max(0, max(ot) - H)

            p_before = ph(a["out_net"]["last_tree_depths"])
            p_after = ph(a["minimizer"]["depths"])
            # порты и (DiaEq) для b и b+
            dia = {}
            ok_dia = True
            for name, bb in (("b", b), ("bplus", bplus)):
                lo = levels_of(orows, bb)
                lm = levels_of(mrows, bb)
                po = cell_ports(orows, lo, rem)
                pm = cell_ports(mrows, lm, add)
                # общий порт: совпадающая координата
                common = None
                for cco in (po["same_row_port"], po["companion_port"]):
                    for ccm in (pm["same_row_port"], pm["companion_port"]):
                        if cco == ccm:
                            common = tuple(cco)
                rec = {"old_cell_ports": po, "new_cell_ports": pm,
                       "common_port": list(common) if common else None}
                if common:
                    M = lo[common[0]][common[1]] if common[0] else b[common[1]]
                    Mm = lm[common[0]][common[1]] if common[0] else b[common[1]]
                    # внешние порты
                    def outer(p, com):
                        for c in (p["same_row_port"], p["companion_port"]):
                            if tuple(c) != com:
                                return tuple(c)
                    Lo = outer(po, common)
                    Ln = outer(pm, common)
                    Lv = lo[Lo[0]][Lo[1]] if Lo[0] else bb[Lo[1]]
                    Rv = lm[Ln[0]][Ln[1]] if Ln[0] else bb[Ln[1]]
                    rec.update({"M": M, "M_after": Mm, "L": Lv, "R": Rv,
                                "L_coord": list(Lo), "R_coord": list(Ln),
                                "dia_eq": max(M, Lv) == max(Mm, Rv),
                                "cell_levels": [po["cell_level"],
                                                pm["cell_level"]]})
                    ok_dia = ok_dia and rec["dia_eq"]
                else:
                    ok_dia = False
                dia[name] = rec
            # diff внутренних портов
            port_diff = {}
            for name, bb in (("b", b), ("bplus", bplus)):
                lo = levels_of(orows, bb)
                lm = levels_of(mrows, bb)
                d = []
                for x in range(n):
                    keys = set(lo[x]) | set(lm[x])
                    for y in sorted(keys):
                        v1 = lo[x].get(y)
                        v2 = lm[x].get(y)
                        if v1 != v2:
                            d.append({"coord": [x, y], "before": v1,
                                      "after": v2})
                port_diff[name] = d
            # companion-проверка новой ячейки
            pn = cell_ports(mrows, levels_of(mrows, b), add)
            z = pn["z"]
            comp = (z - 1, add[1])
            comp_ok = z - 1 <= add[1] or bool(
                (mrows[comp[0]] >> comp[1]) & 1)
            # tagged replay и размер
            to_o = tagged_outputs(orows, b, {v})
            to_m = tagged_outputs(mrows, b, {v})
            size_o = sum(r.bit_count() - 1 for r in orows)
            size_m = sum(r.bit_count() - 1 for r in mrows)
            exact_ok = (max(to_o) == (H, True) and
                        max(to_m) == (H, True) and
                        size_o == size_m == s)
            stats["total"] += 1
            stats["dia_ok" if ok_dia else "dia_fail"] += 1
            stats["ph_minus1" if p_before - p_after == 1
                  else "ph_other"] += 1
            stats["exact_ok" if exact_ok else "exact_fail"] += 1
            stats["comp_ok" if comp_ok else "comp_fail"] += 1
            fh.write(json.dumps({
                "b": list(b), "H": H, "v": v, "q": q, "s_tagged": s,
                "out_rows": [hex(r) for r in orows],
                "min_rows": [hex(r) for r in mrows],
                "removed": list(rem), "added": list(add),
                "out_tree_depths": a["out_net"]["last_tree_depths"],
                "min_tree_depths": a["minimizer"]["depths"],
                "p_H": [p_before, p_after],
                "dia": dia, "port_diff": port_diff,
                "companion_ok": comp_ok,
                "tagged_out": [list(t) for t in to_o],
                "tagged_min": [list(t) for t in to_m],
                "size": [size_o, size_m],
            }) + "\n")
    fh.close()
    print(dict(stats), f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
