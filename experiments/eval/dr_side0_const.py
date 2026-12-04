"""Константное fed-состояние для Side0-DP (предложение теоретика
2026-12-02):  (rho, E_-, c0, t1, t2, d(v)) — без списка строк и без
численной сетки.

Обоснование формата:
  - E_- (max непоследних outputs) — одна пара (c,s): max-plus замкнут;
  - C_- (число excess-строк среди непоследних, обрезанное на 2) —
    (c0, t1<=t2):  C_-(P) = min(2, c0 + #{t_i <= P});
  - хранится именно ИСКЛЮЧЁННЫЙ счётчик: полный C = C_- + [последняя
    строка > H] выводится через rho (последняя строка = 1+max(rho,P)),
    обратное вычитание из обрезанного полного неоднозначно;
  - cap-2 арифметика композируется точно: насыщение поглощающее,
    а для предиката "cnt <= 1" значения >= 2 неразличимы;
  - состояния с c0 = 2 мертвы для q0: их непоследние excess-строки
    сохраняются в любом продолжении -> отбрасываются сразу.

Композиция (всё символически):
  D_L   = 1 + max(rho_L, P)                 (пара)
  C_-'  = min(2, C_L_full(P) + C_-R(D_L(P)))  (пороги сдвигаются feed'ом)
  E_-'  = max(E_full_L, E_-R(D_L))          (пары)
  rho'  = 1 + max(rho_R(D_L), rho_L)

Доминирование: пары p1<=p2 forall P>=0 <=> s1<=s2 и max(c1,s1)<=
max(c2,s2); C_- сравнивается в точках объединения порогов.

Сверка: против списочного dp_side0 (сам сверен с brute на 9305 задачах)
на корпусах A (N=4,5), B (TallBoundary+DEx), 133 зональных mu=1.

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_side0_const.py
"""
from __future__ import annotations

import json
import sys
import time
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from dr_interval_dp import pval, pmax, pshift, pfeed, NEG, h_window
from dr_side0_dp import dp_side0

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")
REPORT = OUT / "dr_side0_const_report.md"

NEGS = -10**6


# --------------------------------------------------------- cap-2 cnt

def cnt_val(cnt, P):
    c0, th = cnt
    return min(2, c0 + sum(1 for t in th if t <= P))


def cnt_cap2(c0, th):
    th = sorted(th)[: max(0, 2 - c0)]
    return (min(c0, 2), tuple(th))


def ind_of_pair(pair, H):
    """Индикатор pair(P) > H: ('always'|порог t|None)."""
    c, s = pair
    if c > H:
        return "always"
    if s > 0:
        return H - s + 1
    return None


def cnt_add_ind(cnt, ind):
    c0, th = cnt
    if ind == "always":
        return cnt_cap2(c0 + 1, th)
    if ind is None:
        return cnt_cap2(c0, th)
    return cnt_cap2(c0, list(th) + [ind])


def cnt_feed(cnt, feed_pair):
    """cnt(x) при x = feed(P) = max(fc, P+fs)."""
    c0, th = cnt
    fc, fs = feed_pair
    n_c0, n_th = c0, []
    for t in th:
        if fc >= t:
            n_c0 += 1
        elif fs > 0:
            n_th.append(t - fs)
    return cnt_cap2(n_c0, n_th)


def cnt_add(a, b):
    """min(2, a + b) для cap-2 функций: точно, насыщение поглощает."""
    if a[0] >= 2 or b[0] >= 2:
        return (2, ())
    c0 = a[0] + b[0]
    th = list(a[1]) + list(b[1])
    return cnt_cap2(c0, th)


def last_pair(rho):
    """Последняя строка блока: 1 + max(rho(P), P)."""
    return pmax(pshift(rho, 1), (NEG, 1))


# ------------------------------------------------------------ states

def c_leaf(lo, b, v):
    return {"lo": lo, "hi": lo, "rho": (b[lo], NEGS),
            "Ee": (NEG, NEG), "cnt": (0, ()),
            "dv": 0 if v == lo else None, "bp": ("leaf",)}


def c_full_cnt(S, H):
    return cnt_add_ind(S["cnt"], ind_of_pair(last_pair(S["rho"]), H))


def c_full_E(S):
    return pmax(S["Ee"], last_pair(S["rho"]))


def c_compose(SL, SR, H, v):
    rhoL, rhoR = SL["rho"], SR["rho"]
    D_L = last_pair(rhoL)
    cnt = cnt_add(c_full_cnt(SL, H), cnt_feed(SR["cnt"], D_L))
    Ee = pmax(c_full_E(SL), pfeed(SR["Ee"], D_L))
    rho = pshift(pmax(pfeed(rhoR, D_L), rhoL), 1)
    if SL["dv"] is not None:
        dv = SL["dv"] + 1
    elif SR["dv"] is not None:
        dv = SR["dv"] + 1
    else:
        dv = None
    return {"lo": SL["lo"], "hi": SR["hi"], "rho": rho, "Ee": Ee,
            "cnt": cnt, "dv": dv, "bp": ("node", SR["lo"], SL, SR)}


def pair_le(p1, p2):
    return p1[1] <= p2[1] and max(p1[0], p1[1]) <= max(p2[0], p2[1])


def cnt_le(c1, c2):
    pts = {0} | set(c1[1]) | set(c2[1])
    return all(cnt_val(c1, P) <= cnt_val(c2, P) for P in pts)


def c_prune(sums):
    """Мёртвые (c0=2) отброшены снаружи; доминирование по
    (rho, E_-, C_-) символически, внутри классов d(v)."""
    by_dv = {}
    for s in sums:
        if s["cnt"][0] >= 2:
            continue                      # мёртво для side-0
        by_dv.setdefault(s["dv"], []).append(s)
    out = []
    for dv, group in by_dv.items():
        uniq = {}
        for s in group:
            uniq.setdefault((s["rho"], s["Ee"], s["cnt"]), s)
        group = list(uniq.values())
        keep = [True] * len(group)
        for i in range(len(group)):
            if not keep[i]:
                continue
            for j in range(len(group)):
                if i == j or not keep[j]:
                    continue
                sj, si = group[j], group[i]
                key_i = (si["rho"], si["Ee"], si["cnt"])
                key_j = (sj["rho"], sj["Ee"], sj["cnt"])
                if pair_le(sj["rho"], si["rho"]) and \
                   pair_le(sj["Ee"], si["Ee"]) and \
                   cnt_le(sj["cnt"], si["cnt"]) and \
                   (key_j != key_i or j < i):
                    keep[i] = False
                    break
        out.extend(s for s, k in zip(group, keep) if k)
    return out


def dp_side0_const(b, H, v):
    n = len(b)
    fed = {}
    for lo in range(1, n):
        fed[(lo, lo)] = [c_leaf(lo, b, v)]
    max_fed = 1
    for w in range(2, n):
        for lo in range(1, n - w + 1):
            hi = lo + w - 1
            sums = []
            for k in range(lo + 1, hi + 1):
                for SL in fed[(lo, k - 1)]:
                    for SR in fed[(k, hi)]:
                        sums.append(c_compose(SL, SR, H, v))
            fed[(lo, hi)] = c_prune(sums)
            max_fed = max(max_fed, len(fed[(lo, hi)]))
    # root: скаляры, полные E и cnt правого ребёнка
    roots = {0: [{"E": b[0], "D": b[0],
                  "cnt": 1 if b[0] > H else 0, "d0": 0,
                  "dv": 0 if v == 0 else None, "bp": ("leaf",)}]}
    for hi in range(1, n):
        sums = []
        for k in range(1, hi + 1):
            for RL in roots[k - 1]:
                for SR in fed[(k, hi)]:
                    DL = RL["D"]
                    Ef = pval(c_full_E(SR), DL)
                    cf = cnt_val(c_full_cnt(SR, H), DL)
                    sums.append({
                        "hi": hi, "E": max(RL["E"], Ef),
                        "D": pval(last_pair(SR["rho"]), DL),
                        "cnt": min(2, RL["cnt"] + cf),
                        "d0": RL["d0"] + 1,
                        "dv": (RL["dv"] + 1 if RL["dv"] is not None else
                               (SR["dv"] + 1 if SR["dv"] is not None
                                else None)),
                        "bp": ("node", k, RL, SR)})
        # root pruning
        uniq = {}
        for s in sums:
            uniq.setdefault((s["E"], s["D"], s["d0"], s["dv"], s["cnt"]),
                            s)
        group = list(uniq.values())
        keep = []
        for i, si in enumerate(group):
            dom = any(
                j != i and sj["dv"] == si["dv"] and sj["E"] <= si["E"]
                and sj["D"] <= si["D"] and sj["cnt"] <= si["cnt"]
                and sj["d0"] >= si["d0"]
                for j, sj in enumerate(group))
            if not dom:
                keep.append(si)
        roots[hi] = keep
    def pH(s):
        return 2 * n - 2 - s["d0"] + max(s["E"] - H, 0)
    adm0 = [s for s in roots[n - 1]
            if s["D"] == H and s["dv"] is not None
            and b[v] + s["dv"] == H and s["cnt"] <= 1]
    q0 = min((pH(s) for s in adm0), default=None)
    return q0, {"max_fed": max_fed, "root": len(roots[n - 1])}


# ------------------------------------------------------------ main

def main():
    t0 = time.time()
    lines = ["# Константное fed-состояние Side0-DP: сверка", ""]
    bad = tot = 0
    maxfed = 0

    # A: N=4,5 все профили
    for n in (4, 5):
        for b in product((0, 1, 2), repeat=n):
            for H in h_window(b):
                for v in range(n):
                    q1, st = dp_side0_const(b, H, v)
                    q2, _, _ = dp_side0(b, H, v)
                    tot += 1
                    maxfed = max(maxfed, st["max_fed"])
                    if q1 != q2:
                        bad += 1
                        if bad <= 5:
                            print("РАСХОЖДЕНИЕ", b, H, v, q1, q2,
                                  flush=True)
    lines.append(f"## A. N=4,5: {tot} задач, расхождений {bad}, "
                 f"max fed {maxfed}")
    print(f"A: {tot}, расх {bad}, {time.time()-t0:.0f}s", flush=True)

    # B: TallBoundary + DEx
    tb = [json.loads(l) for l in open(OUT / "dr_tallboundary.jsonl")]
    tasks = set()
    for r in tb:
        for vv in r["vs"]:
            tasks.add((tuple(r["b"]), r["H"], vv))
    dx = [json.loads(l) for l in open(OUT / "dr_dex_atlas.jsonl")]
    for r in dx:
        tasks.add((tuple(r["b"]), r["H"], r["v"]))
    bad_b = 0
    for (b, H, v) in sorted(tasks):
        q1, st = dp_side0_const(b, H, v)
        q2, _, _ = dp_side0(b, H, v)
        maxfed = max(maxfed, st["max_fed"])
        if q1 != q2:
            bad_b += 1
            if bad_b <= 5:
                print("РАСХОЖДЕНИЕ B", b, H, v, q1, q2, flush=True)
    lines.append(f"## B. TallBoundary+DEx: {len(tasks)} задач, "
                 f"расхождений {bad_b}, max fed {maxfed}")
    print(f"B: {len(tasks)}, расх {bad_b}, {time.time()-t0:.0f}s",
          flush=True)

    # 133 зональных mu=1: q0 = None?
    recs = [json.loads(l)
            for l in open(OUT / "dr_zside_structural.jsonl")]
    min1 = [(tuple(r["b"]), r["H"], r["v"]) for r in recs
            if min(m["side"] for m in r["minimizers"]) == 1]
    none_cnt = 0
    for b, H, v in min1:
        q1, _ = dp_side0_const(b, H, v)
        if q1 is None:
            none_cnt += 1
    lines.append(f"## 133 зональных mu=1: q0=None у {none_cnt}/133")
    lines.append(f"- max fed-фронтир (все корпуса): {maxfed}")
    lines.append(f"- время: {time.time()-t0:.0f}s")
    REPORT.write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
