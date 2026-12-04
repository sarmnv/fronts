"""Точный интервальный DP для min(p_H, side) с backpointers
(линия "canonical summary" теоретика, 2026-12-02) + независимая сверка
с полным перебором деревьев.

Семантика блока [lo,hi] (lo >= 1), присоединённого к префиксу с выходом
P (o_{lo-1} := P):  o_x = 1 + max(same-row цепь, o_{s1-1}), где
o_{lo-1} := P.  Каждый порт/выход блока — функция P вида
max(c, P + s), s >= 0 (проверено на 20524 outputs).

Композиция fed-блоков T=(L,R), split k (проверена на 36450 случаях,
0 расхождений):
    D_L(P)   = 1 + max(rho_L(P), P)
    строки L входят без изменений; строки R — с feed D_L(P);
    строка hi ЗАМЕНЯЕТСЯ:  o_hi^T = max(2+rho_R(D_L(P)), 2+rho_L(P), 1+P);
    rho_T(P) = 1 + max(rho_R(D_L(P)), rho_L(P)).
Root-блоки [0,hi] (без префикса; строка 0: o_0 = b_0):
    E_T = max(E_L, E_R(D_L)),  A_T = A_L + A_R(D_L),
    D_T = o_hi^R(D_L)   (корневая ячейка (0,hi) поправки не даёт).

Pruning: внутри fed-интервала summary с одинаковым d(v) сравниваются
по (rho, E, A) поточечно на сетке P in [0, P_max]; доминируемые
отбрасываются (обоснование: все downstream-формы монотонны по feed,
поэтому (<=,<=,<=) сохраняется композицией).

Сверка:
  A) все профили b in {0,1,2}^n, n=4,5, H из h_window, все v:
     q, число минимизаторов, min side, множество depths минимизаторов
     против полного перебора деревьев;
  B) все задачи dr_tallboundary.jsonl (per-v) и dr_dex_atlas.jsonl:
     те же величины против полного перебора.

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_interval_dp.py
"""
from __future__ import annotations

import json
import sys
import time
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import dr_core as dr

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")
REPORT = OUT / "dr_interval_dp_report.md"

NEG = -10**9
NEGS = -10**6          # наклон -inf: константные порты


# ------------------------------------------------------------- pairs

def pval(pair, P):
    return max(pair[0], P + pair[1])


def pmax(p1, p2):
    return (max(p1[0], p2[0]), max(p1[1], p2[1]))


def pshift(p, k):
    return (p[0] + k, p[1] + k)


def pfeed(pair, feed):
    """pair(feed(P)): max(c, feed(P) + s) как пара."""
    c, s = pair
    fc, fs = feed
    return (max(c, fc + s), fs + s)


# ---------------------------------------------------------- summaries
# fed summary: dict(lo, hi, rho, rows [пары по строкам lo..hi],
#                   dv (d(v) или None), bp)
# root summary: dict(hi, E, A, D, d0, dv, bp)

def fed_leaf(lo, b, v):
    return {"lo": lo, "hi": lo, "rho": (b[lo], NEGS),
            "rows": [(b[lo] + 1, 1)],
            "dv": 0 if v == lo else None,
            "bp": ("leaf",)}


def fed_compose(SL, SR, v):
    k = SR["lo"]
    rhoL, rhoR = SL["rho"], SR["rho"]
    D_L = pshift(pmax(rhoL, (NEG, 0)), 1)     # 1 + max(rho_L(P), P)
    rowsR = [pfeed(r, D_L) for r in SR["rows"]]
    hi_pair = pmax(pmax(pshift(pfeed(rhoR, D_L), 2), pshift(rhoL, 2)),
                   pshift((NEG, 0), 1))       # 1 + P
    rows = SL["rows"] + rowsR[:-1] + [hi_pair]
    rho = pshift(pmax(pfeed(rhoR, D_L), rhoL), 1)
    if SL["dv"] is not None:
        dv = SL["dv"] + 1
    elif SR["dv"] is not None:
        dv = SR["dv"] + 1
    else:
        dv = None
    return {"lo": SL["lo"], "hi": SR["hi"], "rho": rho, "rows": rows,
            "dv": dv, "bp": ("node", k, SL, SR)}


def fE(S, P, excl_last=False):
    rows = S["rows"][:-1] if excl_last else S["rows"]
    return max(pval(r, P) for r in rows) if rows else NEG


def fA(S, P, H, excl_last=False):
    rows = S["rows"][:-1] if excl_last else S["rows"]
    return sum(max(pval(r, P) - H, 0) for r in rows)


def root_leaf(b, H, v):
    return {"hi": 0, "E": b[0], "A": max(b[0] - H, 0), "D": b[0],
            "d0": 0, "dv": 0 if v == 0 else None, "bp": ("leaf",)}


def root_compose(RL, SR, H, v):
    DL = RL["D"]
    E = max(RL["E"], fE(SR, DL))
    A = RL["A"] + fA(SR, DL, H)
    D = pval(SR["rows"][-1], DL)
    if RL["dv"] is not None:
        dv = RL["dv"] + 1
    elif SR["dv"] is not None:
        dv = SR["dv"] + 1
    else:
        dv = None
    return {"hi": SR["hi"], "E": E, "A": A, "D": D,
            "d0": RL["d0"] + 1, "dv": dv, "bp": ("node", SR["lo"], RL, SR)}


# ------------------------------------------------------------ pruning

def prune_fed(sums, H, P_max):
    """Доминирование по (rho, E_excl, A_excl): при композиции последняя
    строка правого блока ЗАМЕНЯЕТСЯ, поэтому полные E, A не контролируют
    продолжение (найден реальный зазор: 621/2094 пар).  Полные версии
    следуют из исключённых + rho: последняя строка = 1 + max(rho, P)."""
    by_dv = {}
    for s in sums:
        by_dv.setdefault(s["dv"], []).append(s)
    out = []
    for dv, group in by_dv.items():
        # дедупликация
        uniq = {}
        for s in group:
            key = (s["rho"], tuple(s["rows"]))
            uniq.setdefault(key, s)
        group = list(uniq.values())
        # попарное доминирование на сетке
        grid = range(0, P_max + 1)
        vals = []
        for s in group:
            rho_v = tuple(pval(s["rho"], P) for P in grid)
            E_v = tuple(fE(s, P, excl_last=True) for P in grid)
            A_v = tuple(fA(s, P, H, excl_last=True) for P in grid)
            vals.append((rho_v, E_v, A_v))
        keep = [True] * len(group)
        for i in range(len(group)):
            if not keep[i]:
                continue
            for j in range(len(group)):
                if i == j or not keep[j]:
                    continue
                ri, Ei, Ai = vals[i]
                rj, Ej, Aj = vals[j]
                if all(a <= b for a, b in zip(rj, ri)) and \
                   all(a <= b for a, b in zip(Ej, Ei)) and \
                   all(a <= b for a, b in zip(Aj, Ai)) and \
                   (vals[j] != vals[i] or j < i):
                    keep[i] = False
                    break
        out.extend(s for s, k in zip(group, keep) if k)
    return out


def prune_root(sums):
    uniq = {}
    for s in sums:
        key = (s["E"], s["A"], s["D"], s["d0"], s["dv"])
        uniq.setdefault(key, s)
    group = list(uniq.values())
    keep = []
    for i, si in enumerate(group):
        dom = False
        for j, sj in enumerate(group):
            if i == j:
                continue
            if (sj["dv"] == si["dv"] and sj["E"] <= si["E"]
                    and sj["A"] <= si["A"] and sj["D"] <= si["D"]
                    and sj["d0"] >= si["d0"]
                    and (sj["E"], sj["A"], sj["D"], sj["d0"])
                    != (si["E"], si["A"], si["D"], si["d0"])):
                dom = True
                break
        if not dom:
            keep.append(si)
    return keep


# ------------------------------------------------------------------ DP

def dp_task(b, H, v, prune=True):
    """min(p_H, side) по всем деревьям; возвращает q, минимизаторы
    (summaries), min side, статистику."""
    n = len(b)
    P_max = max(b) + 2 * n + 2
    fed = {}                     # (lo, hi) -> [summaries]
    for lo in range(1, n):
        fed[(lo, lo)] = [fed_leaf(lo, b, v)]
    for width in range(2, n):
        for lo in range(1, n - width + 1):
            hi = lo + width - 1
            sums = []
            for k in range(lo + 1, hi + 1):
                for SL in fed[(lo, k - 1)]:
                    for SR in fed[(k, hi)]:
                        sums.append(fed_compose(SL, SR, v))
            fed[(lo, hi)] = prune_fed(sums, H, P_max) if prune else sums
    roots = {0: [root_leaf(b, H, v)]}
    stats = {"fed_sizes": {str(k2): len(v2) for k2, v2 in fed.items()}}
    for hi in range(1, n):
        sums = []
        for k in range(1, hi + 1):
            for RL in roots[k - 1]:
                for SR in fed[(k, hi)]:
                    sums.append(root_compose(RL, SR, H, v))
        roots[hi] = prune_root(sums) if prune else sums
    stats["root_size"] = len(roots[n - 1])

    def pH(s):
        return 2 * n - 2 - s["d0"] + max(s["E"] - H, 0)

    adm = [s for s in roots[n - 1]
           if s["D"] == H and s["dv"] is not None and b[v] + s["dv"] == H]
    if not adm:
        return None, [], None, stats
    q = min(pH(s) for s in adm)
    mins = [s for s in adm if pH(s) == q]
    min_side = min(s["A"] - max(s["E"] - H, 0) for s in mins)
    return q, mins, min_side, stats


def reconstruct(s, lo, hi):
    """Дерево (split, left, right) из backpointers."""
    if s["bp"][0] == "leaf":
        return None
    _, k, SL, SR = s["bp"]
    return (k, reconstruct(SL, lo, k - 1), reconstruct(SR, k, hi))


# ------------------------------------------------------- brute force

def brute_task(b, H, v):
    n = len(b)
    cand = []
    for t in dr.gen_trees(0, n - 1):
        cells = dr.tree_cells(t, 0, n - 1)
        rows = dr.cells_to_rows(cells, n)
        o = dr.eval_int(rows, b)[1]
        if o[-1] != H:
            continue
        depths = dr.tree_depths(t, 0, n - 1)
        if b[v] + depths[v] != H:
            continue
        B = 2 * n - 2 - depths[0]
        E = max(o)
        K = E - H
        S = sum(max(x - H, 0) for x in o)
        cand.append((B + K, S - K, tuple(depths[i] for i in range(n))))
    if not cand:
        return None, [], None
    q = min(c[0] for c in cand)
    mins = [c for c in cand if c[0] == q]
    return q, mins, min(c[1] for c in mins)


def h_window(b):
    n = len(b)
    hi = max(b) + n
    return [H for H in range(1, hi + 1)
            if dr.arrival_snir_C(b, H) >= n - 1]


# ------------------------------------------------------------ checks

def check_task(b, H, v):
    # значения — с pruning (проверка доминирования), счёт и depths —
    # без pruning (pruning правомерно сливает деревья с равным исходом)
    q_d, mins_d, ms_d, stats = dp_task(b, H, v, prune=True)
    q_u, mins_u, ms_u, _ = dp_task(b, H, v, prune=False)
    q_b, mins_b, ms_b = brute_task(b, H, v)
    if q_d != q_b or ms_d != ms_b:
        return {"ok": False, "dp_values": (q_d, ms_d),
                "brute": (q_b, ms_b)}
    if q_u != q_b or ms_u != ms_b or len(mins_u) != len(mins_b):
        return {"ok": False, "dp_unpruned": (q_u, len(mins_u), ms_u),
                "brute": (q_b, len(mins_b), ms_b)}
    # множества depths минимизаторов (unpruned)
    n = len(b)
    dp_depths = set()
    for s in mins_u:
        t = reconstruct(s, 0, n - 1)
        d = dr.tree_depths(t, 0, n - 1)
        dp_depths.add(tuple(d[i] for i in range(n)))
    b_depths = {m[2] for m in mins_b}
    if dp_depths != b_depths:
        return {"ok": False, "depths_dp": sorted(dp_depths),
                "depths_brute": sorted(b_depths)}
    return {"ok": True, "stats": stats}


def main():
    t0 = time.time()
    lines = ["# Интервальный DP: независимая реализация и сверка", "",
             "Режимы: значения (q, min side) — DP с Pareto-pruning "
             "(проверка правила доминирования); счёт минимизаторов и "
             "множества depths — DP без pruning (pruning правомерно "
             "сливает деревья с равным исходом). Обе сверки против "
             "полного перебора деревьев.", ""]

    # --- A: полный скан N=4,5 ---
    bad = []
    tot = 0
    max_fed = 0
    for n in (4, 5):
        for b in product((0, 1, 2), repeat=n):
            for H in h_window(b):
                for v in range(n):
                    r = check_task(b, H, v)
                    tot += 1
                    if not r["ok"]:
                        bad.append((b, H, v, r))
                    else:
                        for sz in r["stats"]["fed_sizes"].values():
                            max_fed = max(max_fed, sz)
    lines.append(f"## A. Полный скан N=4,5 (b in {{0,1,2}}^n, все H, все v)")
    lines.append(f"- задач: {tot}, расхождений DP vs перебор: {len(bad)}")
    lines.append(f"- максимальный размер fed-summary после pruning: {max_fed}")
    for x in bad[:5]:
        lines.append(f"  - РАСХОЖДЕНИЕ: {x}")
    print(f"A: {tot} задач, расхождений {len(bad)}, {time.time()-t0:.0f}s",
          flush=True)

    # --- B: TallBoundary + DEx задачи ---
    tb = [json.loads(l) for l in open(OUT / "dr_tallboundary.jsonl")]
    tasks = set()
    for r in tb:
        for vv in r["vs"]:
            tasks.add((tuple(r["b"]), r["H"], vv))
    dx = [json.loads(l) for l in open(OUT / "dr_dex_atlas.jsonl")]
    for r in dx:
        tasks.add((tuple(r["b"]), r["H"], r["v"]))
    bad_b = []
    max_fed_b = 0
    for (b, H, v) in sorted(tasks):
        r = check_task(b, H, v)
        if not r["ok"]:
            bad_b.append((b, H, v, r))
        else:
            for sz in r["stats"]["fed_sizes"].values():
                max_fed_b = max(max_fed_b, sz)
    lines.append("")
    lines.append(f"## B. Задачи TallBoundary (per-v) + DEx")
    lines.append(f"- уникальных задач (b,H,v): {len(tasks)}, "
                 f"расхождений: {len(bad_b)}")
    lines.append(f"- максимальный размер fed-summary: {max_fed_b}")
    for x in bad_b[:5]:
        lines.append(f"  - РАСХОЖДЕНИЕ: {x}")
    print(f"B: {len(tasks)} задач, расхождений {len(bad_b)}, "
          f"{time.time()-t0:.0f}s", flush=True)

    lines.append(f"- время: {time.time()-t0:.0f}s")
    REPORT.write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
