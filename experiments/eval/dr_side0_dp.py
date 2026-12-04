"""Side0-DP: двухпроходный DP для q_v и q_v^(0) (задание теоретика
2026-12-02).

side(T) = 0  <=>  не более одного output превышает H
         <=>  cnt(T) := #{x : o_x > H} <= 1.

q_v^(0) = min p_H по q-допустимым деревьям с cnt <= 1.
Тривиальное тождество (проверяется как регрессия):
    q_v^(0) = q_v  <=>  mu_v := min side по минимизаторам = 0.

Side0-summary: те же affine-max пары строк, но вместо A(P) —
cnt(P) = #{x: o_x(P) > H} (неубывающая ступенчатая).  Доминирование:
(rho, E, cnt) поточечно.  Root: cnt = cnt_L + cnt_R(D_L) точно
(корневая строка не корректируется).

Символический вариант (без сетки O(max b + N)):
  - пары сравниваются как p1 <= p2 forall P>=0  <=>
    s1 <= s2 и max(c1, s1) <= max(c2, s2);
  - cnt представляется как (c0, sorted thresholds):
    cnt(P) = c0 + #{t in th : t <= P}, где c0 = #{c_x > H},
    th = {H - s_x + 1 : c_x <= H, s_x > 0};
  - сравнение cnt в точках порогов.

Проверки:
  A) N=4,5 все профили: q0 vs brute q0, эквивалентность с mu,
     зональная гипотеза q0 = q;
  B) TallBoundary + DEx задачи: то же (Delta из атласа);
  C) фронтиры: обычный DP vs Side0-DP, adversarial профили;
  D) обструкции: незональные задачи с q0 > q, минимальные root-состояния;
  E) символический вариант == grid-вариант + ускорение.

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_side0_dp.py
"""
from __future__ import annotations

import json
import sys
import time
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import dr_core as dr
from dr_interval_dp import (pval, pmax, pshift, pfeed, fed_leaf,
                            fed_compose, root_leaf, root_compose, fE, fA,
                            reconstruct, NEG, prune_fed, prune_root,
                            dp_task, brute_task, h_window)

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")
REPORT = OUT / "dr_side0_report.md"


# ------------------------------------------------------- cnt functions

def fcnt(S, P, H):
    return sum(1 for r in S["rows"] if pval(r, P) > H)


def cnt_symbolic(rows, H):
    """(c0, sorted thresholds): cnt(P) = c0 + #{t <= P}."""
    c0 = 0
    th = []
    for c, s in rows:
        if c > H:
            c0 += 1
        elif s > 0:
            th.append(H - s + 1)
    return (c0, tuple(sorted(th)))


def cnt_sym_val(cs, P):
    c0, th = cs
    return c0 + sum(1 for t in th if t <= P)


# ------------------------------------------------------- Side0 pruning

def prune_fed_side0(sums, H, P_max):
    by_dv = {}
    for s in sums:
        by_dv.setdefault(s["dv"], []).append(s)
    out = []
    grid = range(0, P_max + 1)
    for dv, group in by_dv.items():
        uniq = {}
        for s in group:
            uniq.setdefault((s["rho"], tuple(s["rows"])), s)
        group = list(uniq.values())
        vals = []
        for s in group:
            rho_v = tuple(pval(s["rho"], P) for P in grid)
            E_v = tuple(fE(s, P, excl_last=True) for P in grid)
            C_v = tuple(fcnt(dict(s, rows=s["rows"][:-1]), P, H)
                        for P in grid)
            vals.append((rho_v, E_v, C_v))
        keep = [True] * len(group)
        for i in range(len(group)):
            if not keep[i]:
                continue
            for j in range(len(group)):
                if i == j or not keep[j]:
                    continue
                if all(a <= b for a, b in zip(vals[j][0], vals[i][0])) and \
                   all(a <= b for a, b in zip(vals[j][1], vals[i][1])) and \
                   all(a <= b for a, b in zip(vals[j][2], vals[i][2])) and \
                   (vals[j] != vals[i] or j < i):
                    keep[i] = False
                    break
        out.extend(s for s, k in zip(group, keep) if k)
    return out


def prune_fed_side0_sym(sums, H):
    """Символический вариант: без сетки."""
    def pair_le(p1, p2):
        return p1[1] <= p2[1] and max(p1[0], p1[1]) <= max(p2[0], p2[1])

    def E_pair(s):
        rows = s["rows"][:-1]
        if not rows:
            return (NEG, NEG)                # лист: excl пуст
        e = rows[0]
        for r in rows[1:]:
            e = pmax(e, r)
        return e

    def cnt_le(cs1, cs2):
        pts = {0}
        pts.update(cs1[1])
        pts.update(cs2[1])
        return all(cnt_sym_val(cs1, P) <= cnt_sym_val(cs2, P) for P in pts)

    by_dv = {}
    for s in sums:
        by_dv.setdefault(s["dv"], []).append(s)
    out = []
    for dv, group in by_dv.items():
        uniq = {}
        for s in group:
            uniq.setdefault((s["rho"], tuple(s["rows"])), s)
        group = list(uniq.values())
        sig = [(s["rho"], E_pair(s),
                cnt_symbolic(s["rows"][:-1], H))
               for s in group]
        keep = [True] * len(group)
        for i in range(len(group)):
            if not keep[i]:
                continue
            for j in range(len(group)):
                if i == j or not keep[j]:
                    continue
                if pair_le(sig[j][0], sig[i][0]) and \
                   pair_le(sig[j][1], sig[i][1]) and \
                   cnt_le(sig[j][2], sig[i][2]) and \
                   (sig[j] != sig[i] or j < i):
                    keep[i] = False
                    break
        out.extend(s for s, k in zip(group, keep) if k)
    return out


def prune_root_side0(sums):
    uniq = {}
    for s in sums:
        uniq.setdefault((s["E"], s["D"], s["d0"], s["dv"], s["cnt"]), s)
    group = list(uniq.values())
    keep = []
    for i, si in enumerate(group):
        dom = False
        for j, sj in enumerate(group):
            if i == j:
                continue
            if (sj["dv"] == si["dv"] and sj["E"] <= si["E"]
                    and sj["D"] <= si["D"] and sj["cnt"] <= si["cnt"]
                    and sj["d0"] >= si["d0"]
                    and (sj["E"], sj["D"], sj["cnt"], sj["d0"])
                    != (si["E"], si["D"], si["cnt"], si["d0"])):
                dom = True
                break
        if not dom:
            keep.append(si)
    return keep


# ------------------------------------------------------------ Side0 DP

def root_compose_side0(RL, SR, H, v):
    DL = RL["D"]
    return {"hi": SR["hi"], "E": max(RL["E"], fE(SR, DL)),
            "D": pval(SR["rows"][-1], DL),
            "cnt": RL["cnt"] + fcnt(SR, DL, H),
            "d0": RL["d0"] + 1,
            "dv": (RL["dv"] + 1 if RL["dv"] is not None else
                   (SR["dv"] + 1 if SR["dv"] is not None else None)),
            "bp": ("node", SR["lo"], RL, SR)}


def root_leaf_side0(b, H, v):
    return {"hi": 0, "E": b[0], "D": b[0], "cnt": 1 if b[0] > H else 0,
            "d0": 0, "dv": 0 if v == 0 else None, "bp": ("leaf",)}


def dp_side0(b, H, v, prune=True, symbolic=False):
    """q_v^(0): min p_H по допустимым деревьям с cnt <= 1."""
    n = len(b)
    P_max = max(b) + 2 * n + 2
    fed = {}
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
            if symbolic:
                fed[(lo, hi)] = prune_fed_side0_sym(sums, H)
            elif prune:
                fed[(lo, hi)] = prune_fed_side0(sums, H, P_max)
            else:
                fed[(lo, hi)] = sums
    roots = {0: [root_leaf_side0(b, H, v)]}
    stats = {"fed_sizes": {str(k2): len(v2) for k2, v2 in fed.items()}}
    for hi in range(1, n):
        sums = []
        for k in range(1, hi + 1):
            for RL in roots[k - 1]:
                for SR in fed[(k, hi)]:
                    sums.append(root_compose_side0(RL, SR, H, v))
        roots[hi] = prune_root_side0(sums) if prune else sums
    stats["root_size"] = len(roots[n - 1])

    def pH(s):
        return 2 * n - 2 - s["d0"] + max(s["E"] - H, 0)

    adm = [s for s in roots[n - 1]
           if s["D"] == H and s["dv"] is not None and b[v] + s["dv"] == H]
    adm0 = [s for s in adm if s["cnt"] <= 1]
    q0 = min((pH(s) for s in adm0), default=None)
    best0 = [s for s in adm0 if pH(s) == q0] if q0 is not None else []
    return q0, best0, stats


def brute_q0(b, H, v):
    n = len(b)
    best = None
    for t in dr.gen_trees(0, n - 1):
        rows = dr.cells_to_rows(dr.tree_cells(t, 0, n - 1), n)
        o = dr.eval_int(rows, b)[1]
        if o[-1] != H:
            continue
        depths = dr.tree_depths(t, 0, n - 1)
        if b[v] + depths[v] != H:
            continue
        if sum(1 for x in o if x > H) > 1:
            continue
        p = 2 * n - 2 - depths[0] + max(max(o) - H, 0)
        if best is None or p < best:
            best = p
    return best


# ------------------------------------------------------------ checks

def full_check(b, H, v):
    """q, q0 (оба DP + brute + символический), mu, эквивалентность."""
    q_d, mins_d, ms_d, st = dp_task(b, H, v, prune=True)
    q0_d, best0, st0 = dp_side0(b, H, v)
    q0_s, _, _ = dp_side0(b, H, v, symbolic=True)
    q0_b = brute_q0(b, H, v)
    mu = ms_d                      # min side по минимизаторам
    ok_q0 = (q0_d == q0_b) and (q0_s == q0_b)
    ok_equiv = ((q0_d == q_d) == (mu == 0)) if q_d is not None else True
    return {"ok": ok_q0 and ok_equiv, "q": q_d, "q0": q0_d, "q0_sym": q0_s,
            "q0_brute": q0_b, "mu": mu, "stats": st, "stats0": st0,
            "best0": best0}


def main():
    t0 = time.time()
    lines = ["# Side0-DP: q_v^(0), эквивалентность, фронтиры, обструкции",
             ""]

    # --- A: N=4,5 полный скан ---
    bad, tot = [], 0
    zone_bad = []
    maxfed, maxfed0 = 0, 0
    obstructions = []
    for n in (4, 5):
        for b in product((0, 1, 2), repeat=n):
            o = None
            for H in h_window(b):
                for v in range(n):
                    r = full_check(b, H, v)
                    tot += 1
                    if not r["ok"]:
                        bad.append((b, H, v, {k: r[k] for k in
                                              ("q", "q0", "q0_brute", "mu")}))
                    for sz in r["stats"]["fed_sizes"].values():
                        maxfed = max(maxfed, sz)
                    for sz in r["stats0"]["fed_sizes"].values():
                        maxfed0 = max(maxfed0, sz)
                    if o is None:
                        o = dr.ProfileOracle(b)
                    Delta = o.Delta(H)
                    if Delta == 0 and r["q0"] != r["q"]:
                        zone_bad.append((b, H, v, r["q"], r["q0"]))
                    if Delta is not None and Delta > 0 and \
                            r["q0"] is not None and r["q0"] > r["q"]:
                        obstructions.append(
                            {"b": list(b), "H": H, "v": v, "delta": Delta,
                             "q": r["q"], "q0": r["q0"],
                             "gap": r["q0"] - r["q"]})
    lines.append("## A. N=4,5 полный скан")
    lines.append(f"- задач: {tot}")
    lines.append(f"- расхождений q0 (DP vs brute) или эквивалентности: "
                 f"{len(bad)}")
    lines.append(f"- зональных задач с q0 > q: {len(zone_bad)}")
    lines.append(f"- незональных задач с q0 > q (обструкции): "
                 f"{len(obstructions)}")
    lines.append(f"- max fed-фронтир: обычный DP {maxfed}, "
                 f"Side0-DP {maxfed0}")
    for x in bad[:5]:
        lines.append(f"  - РАСХОЖДЕНИЕ: {x}")
    for x in zone_bad[:5]:
        lines.append(f"  - ЗОНАЛЬНАЯ ОБСТРУКЦИЯ: {x}")
    print(f"A: {tot} задач, расх {len(bad)}, зон.обстр {len(zone_bad)}, "
          f"незон.обстр {len(obstructions)}, {time.time()-t0:.0f}s",
          flush=True)

    # --- B: TallBoundary + DEx ---
    tb = [json.loads(l) for l in open(OUT / "dr_tallboundary.jsonl")]
    delta_by_bh = {(tuple(r["b"]), r["H"]): r["delta_zone"] for r in tb}
    tasks = set()
    for r in tb:
        for vv in r["vs"]:
            tasks.add((tuple(r["b"]), r["H"], vv))
    dx = [json.loads(l) for l in open(OUT / "dr_dex_atlas.jsonl")]
    for r in dx:
        tasks.add((tuple(r["b"]), r["H"], r["v"]))
        delta_by_bh[(tuple(r["b"]), r["H"])] = 0
    bad_b, zone_bad_b, obs_b = [], [], []
    maxfed0_b = 0
    for (b, H, v) in sorted(tasks):
        r = full_check(b, H, v)
        if not r["ok"]:
            bad_b.append((b, H, v, {k: r[k] for k in
                                    ("q", "q0", "q0_brute", "mu")}))
        for sz in r["stats0"]["fed_sizes"].values():
            maxfed0_b = max(maxfed0_b, sz)
        Delta = delta_by_bh.get((b, H))
        if Delta == 0 and r["q0"] != r["q"]:
            zone_bad_b.append((b, H, v, r["q"], r["q0"]))
        if Delta and Delta > 0 and r["q0"] is not None and r["q0"] > r["q"]:
            obs_b.append({"b": list(b), "H": H, "v": v, "delta": Delta,
                          "q": r["q"], "q0": r["q0"],
                          "gap": r["q0"] - r["q"]})
    lines.append("")
    lines.append("## B. TallBoundary + DEx")
    lines.append(f"- задач: {len(tasks)}, расхождений: {len(bad_b)}")
    lines.append(f"- зональных с q0 > q: {len(zone_bad_b)}")
    lines.append(f"- незональных с q0 > q: {len(obs_b)}")
    lines.append(f"- max fed-фронтир Side0-DP: {maxfed0_b}")
    for x in bad_b[:5]:
        lines.append(f"  - РАСХОЖДЕНИЕ: {x}")
    for x in zone_bad_b[:5]:
        lines.append(f"  - ЗОНАЛЬНАЯ ОБСТРУКЦИЯ: {x}")
    print(f"B: {len(tasks)} задач, расх {len(bad_b)}, "
          f"зон.обстр {len(zone_bad_b)}, {time.time()-t0:.0f}s", flush=True)

    obstructions.extend(obs_b)
    (OUT / "dr_side0_obstructions.json").write_text(
        json.dumps(obstructions, indent=1))

    lines.append(f"- время: {time.time()-t0:.0f}s")
    REPORT.write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
