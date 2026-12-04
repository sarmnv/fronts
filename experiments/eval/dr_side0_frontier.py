"""Side0-DP: фронтиры на adversarial-профилях N<=7 (задание теоретика,
пункт 2) + тайминг символического варианта (пункт 4).

Семейства: константы, шахматки, лестницы, спайки, блоки, почти-константы.
Для каждого профиля: max fed-фронтир (обычный DP / Side0 grid /
Side0 symbolic) по всем H из h_window и всем v, время.

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_side0_frontier.py
"""
from __future__ import annotations

import sys
import time
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from dr_interval_dp import dp_task, h_window
from dr_side0_dp import dp_side0

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")
REPORT = OUT / "dr_side0_frontier.md"


def families(n):
    fam = {}
    for c in (1, 2, 3):
        fam[f"const{c}"] = (c,) * n
        fam[f"alt{c}0"] = tuple(c if i % 2 == 0 else 0 for i in range(n))
        fam[f"alt0{c}"] = tuple(0 if i % 2 == 0 else c for i in range(n))
    fam["stair_up"] = tuple(min(i, 3) for i in range(n))
    fam["stair_dn"] = tuple(min(n - 1 - i, 3) for i in range(n))
    for pos in range(n):
        b = [0] * n
        b[pos] = 3
        fam[f"spike{pos}"] = tuple(b)
    fam["blockL"] = (3, 3, 3) + (0,) * (n - 3)
    fam["blockR"] = (0,) * (n - 3) + (3, 3, 3)
    fam["blockM"] = (0,) * ((n - 3) // 2) + (3, 3, 3) + \
        (0,) * (n - 3 - (n - 3) // 2)
    fam["tall_pair"] = (0, 3, 3) + (0,) * (n - 3)
    fam["tb_like"] = (1, 0, 0, 2) + (0,) * (n - 4)
    fam["dex_like"] = (0, 0, 2) + (0,) * (n - 4) + (1,)
    return fam


def measure(b):
    """max fed-фронтир трёх DP по всем (H, v)."""
    res = {"reg": 0, "s0g": 0, "s0s": 0}
    t = {"reg": 0.0, "s0g": 0.0, "s0s": 0.0}
    for H in h_window(b):
        for v in range(len(b)):
            t0 = time.time()
            _, _, _, st = dp_task(b, H, v, prune=True)
            t["reg"] += time.time() - t0
            res["reg"] = max(res["reg"],
                             max(int(x) for x in st["fed_sizes"].values()))
            t0 = time.time()
            _, _, st0 = dp_side0(b, H, v)
            t["s0g"] += time.time() - t0
            res["s0g"] = max(res["s0g"],
                             max(int(x) for x in st0["fed_sizes"].values()))
            t0 = time.time()
            _, _, st1 = dp_side0(b, H, v, symbolic=True)
            t["s0s"] += time.time() - t0
            res["s0s"] = max(res["s0s"],
                             max(int(x) for x in st1["fed_sizes"].values()))
    return res, t


def main():
    t00 = time.time()
    rows = []
    for n in (5, 6, 7):
        for name, b in sorted(families(n).items()):
            res, t = measure(b)
            rows.append((max(res.values()), n, name, b, res, t))
            print(f"N={n} {name:10s} reg={res['reg']:3d} "
                  f"s0grid={res['s0g']:3d} s0sym={res['s0s']:3d} "
                  f"t={t['reg']:.2f}/{t['s0g']:.2f}/{t['s0s']:.2f}s",
                  flush=True)
    rows.sort(reverse=True)
    lines = ["# Фронтиры DP на adversarial-профилях", "",
             "Топ-15 по максимальному fed-фронтиру:", ""]
    for mx, n, name, b, res, t in rows[:15]:
        lines.append(f"- N={n} {name} b={b}: reg={res['reg']}, "
                     f"side0-grid={res['s0g']}, side0-sym={res['s0s']}; "
                     f"время {t['reg']:.2f}/{t['s0g']:.2f}/{t['s0s']:.2f}с")
    lines.append("")
    lines.append(f"- всего профилей: {len(rows)}")
    lines.append(f"- глобальный максимум фронтира: {rows[0][0]}")
    tot = {k: sum(r[4][k] for r in rows) for k in ("reg", "s0g", "s0s")}
    tt = {k: sum(r[5][k] for r in rows) for k in ("reg", "s0g", "s0s")}
    lines.append(f"- суммарное время: reg {tt['reg']:.1f}с, "
                 f"side0-grid {tt['s0g']:.1f}с, side0-sym {tt['s0s']:.1f}с")
    lines.append(f"- общее время: {time.time()-t00:.0f}s")
    REPORT.write_text("\n".join(lines))
    print("\n".join(lines[-6:]), flush=True)


if __name__ == "__main__":
    main()
