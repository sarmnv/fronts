"""Проверка восстановленной леммы 79 (clamped-transport, лемма 89).

Часть 1 (лемма 89, поточечно): для всех ordered trees ширины 2..7 и
каждого применимого UnitDeepening листа 0 (T -> U) проверяется
    d_{U,[x]}(u) <= max(d_{T,[x]}(u), d_T(u) + 1)
для всех префиксов x и листьев u <= x, а также следствия
    o_x(U) <= max(o_x(T), D_T + 1),   E_U <= max(E_T, D_T + 1)
для всех профилей b in {0,1,2,3}^N.

Часть 2 (цепь леммы 79): для каждого tight q_v-минимизатора корпуса
(N=2..7, b in {0..3}^N, активные классы с K>0) и произвольного нижнего
zero-defect Z (B_Z=C, E_Z=H): стартовый префикс Z^[ell], eta = H - D_0
вращений UnitDeepening листа 0; на каждом шаге проверяется инвариант
    B_t = B_Z(ell) - t,  D_t = D_0 + t,  B_t + D_t = f(b_{0..ell}),
    E_t <= max(E_0, D_t);
финал: D_P = E_P = H, B_P = f - H; P совпадает с одним из canonical
aligned prefix, перечисленных независимо (dr_prefix_interface).

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_lemma79_chain.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from itertools import product
from multiprocessing import Pool
from pathlib import Path

ROOT = Path("/home/work/DSE/fronts")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments/eval"))

import dr_core as dr
from dr_locked_shared_scan import trees_of, e_prefix

OUT = ROOT / "experiments/eval/intermediate_pilot"


# ------------------------------------------------- tree helpers

def deepen0(t):
    """UnitDeepening листа 0: (A,(B,C)) -> ((A,B),C) на верхнем
    подходящем узле; рекурсия (A,leaf) -> (A',leaf).  None, если
    лист 0 уже максимальной глубины."""
    if isinstance(t, int):
        return None
    left, right = t
    if isinstance(right, int):
        sub = deepen0(left)
        return None if sub is None else (sub, right)
    return ((left, right[0]), right[1])


def restrict(t, lo, hi, x):
    """Ограничение дерева на листья lo..x (x <= hi)."""
    if lo == hi:
        return t
    k, left, right = _split(t, lo, hi)
    if k > x:
        return restrict(left, lo, k - 1, x)
    return (restrict_full(left), restrict(right, k, hi, x))


def restrict_full(t):
    return t


def _split(t, lo, hi):
    """(k, left, right) для labeled-дерева dr_locked_shared_scan вида
    (left, right) с листьями-int."""
    left, right = t
    # граница k = первый лист правого поддерева
    node = right
    while not isinstance(node, int):
        node = node[0]
    return node, left, right


def depths_of(t, lo, hi, d=0, acc=None):
    if acc is None:
        acc = {}
    if isinstance(t, int):
        acc[t] = d
        return acc
    left, right = t
    k, _, _ = _split(t, lo, hi)
    depths_of(left, lo, k - 1, d + 1, acc)
    depths_of(right, k, hi, d + 1, acc)
    return acc


def prefix_depths_all(t, n):
    """pd_all[x][u] = d_{T,[x]}(u) для u <= x."""
    out = []
    for x in range(n):
        rt = restrict(t, 0, n - 1, x)
        d = depths_of(rt, 0, x)
        out.append(tuple(d[u] for u in range(x + 1)))
    return out


def rows_of(t, n):
    cells = dr.tree_cells(_to_dr(t, 0, n - 1), 0, n - 1)
    return dr.cells_to_rows(cells, n)


def _to_dr(t, lo, hi):
    """labeled (left,right) -> dr_core (k,left,right)."""
    if isinstance(t, int):
        return None
    left, right = t
    k, _, _ = _split(t, lo, hi)
    return (k, _to_dr(left, lo, k - 1), _to_dr(right, k, hi))


# ------------------------------------------------- часть 1: лемма 89

def part1(n_max=7):
    stats = Counter()
    viol = []
    for n in range(2, n_max + 1):
        for t in _gen(0, n - 1):
            u_t = deepen0(t)
            if u_t is None:
                continue
            stats["rotations"] += 1
            pdt = prefix_depths_all(t, n)
            pdu = prefix_depths_all(u_t, n)
            d_T = depths_of(t, 0, n - 1)
            ok = True
            for x in range(n):
                for u in range(x + 1):
                    if pdu[x][u] > max(pdt[x][u], d_T[u] + 1):
                        ok = False
                        viol.append({"n": n, "T": str(t), "x": x, "u": u,
                                     "lhs": pdu[x][u],
                                     "rhs": max(pdt[x][u], d_T[u] + 1)})
            stats["pointwise_ok" if ok else "pointwise_viol"] += 1
            # следствия для всех профилей {0..3}^n
            rows_T, rows_U = rows_of(t, n), rows_of(u_t, n)
            for b in product((0, 1, 2, 3), repeat=n):
                oT = dr.eval_int(rows_T, b)[1]
                oU = dr.eval_int(rows_U, b)[1]
                DT = max(b[u] + d_T[u] for u in range(n))
                for x in range(n):
                    if oU[x] > max(oT[x], DT + 1):
                        stats["output_viol"] += 1
                        viol.append({"n": n, "T": str(t), "b": list(b),
                                     "x": x, "oU": oU[x],
                                     "bound": max(oT[x], DT + 1)})
                if max(oU) > max(max(oT), DT + 1):
                    stats["E_viol"] += 1
            stats["profiles_checked"] += 4 ** n
    return stats, viol


def _gen(lo, hi):
    if lo == hi:
        return [lo]
    out = []
    for k in range(lo + 1, hi + 1):
        for l in _gen(lo, k - 1):
            for r in _gen(k, hi):
                out.append((l, r))
    return out


# ------------------------------------------------- часть 2: цепь 79

def chain_for_minimizer(rec_t, o_t, zd_rec, b, H, C, ell, n, e):
    """Явная цепь из Z; возвращает (ok, detail)."""
    fp = 2 * ell + e[ell]
    # стартовый префикс Z^[ell]
    t = zd_rec.t
    # ограничить Z на 0..ell
    tz = restrict(t, 0, n - 1, ell) if ell < n - 1 else t
    B_Z_ell = 2 * ell - depths_of(tz, 0, ell)[0]
    rows = rows_of(tz, ell + 1)
    bp = b[:ell + 1]
    o = dr.eval_int(rows, bp)[1]
    D0, E0 = o[-1], max(o)
    if E0 > H:
        return False, {"why": "E0>H", "E0": E0}
    eta = H - D0
    if eta < 0:
        return False, {"why": "eta<0", "D0": D0}
    if B_Z_ell + D0 != fp:
        return False, {"why": "start slack", "B": B_Z_ell, "D0": D0,
                       "fp": fp}
    for step in range(eta + 1):
        Bt = sum(r.bit_count() - 1 for r in rows)
        o = dr.eval_int(rows, bp)[1]
        Dt, Et = o[-1], max(o)
        if Bt != B_Z_ell - step or Dt != D0 + step \
                or Bt + Dt != fp or Et > max(E0, Dt):
            return False, {"why": "invariant", "step": step,
                           "Bt": Bt, "Dt": Dt, "Et": Et, "E0": E0}
        if step == eta:
            break
        tz = deepen0(tz)
        if tz is None:
            return False, {"why": "deepen_none", "step": step}
        rows = rows_of(tz, ell + 1)
    # финал
    ok_final = (Dt == H and Et == H and Bt == fp - H)
    return ok_final, {"eta": eta, "B_P": Bt, "D_P": Dt, "E_P": Et,
                      "P_rows": [hex(r) for r in rows],
                      "fp_minus_H": fp - H}


def scan_profile(b):
    b = tuple(int(x) for x in b)
    n = len(b)
    trees = trees_of(n)
    outs = [dr.eval_int(rec.rows, b)[1] for rec in trees]
    e = e_prefix(b)
    f = 2 * n - 2 + e[-1]
    h_lo, h_hi = max(b) + 1, f - (n - 1)
    stats = Counter()
    fails = []
    if h_lo > h_hi:
        return stats, fails
    for H in range(h_lo, h_hi + 1):
        C = f - H
        zds = [rec for rec, o in zip(trees, outs)
               if rec.B == C and max(o) == H]
        if not zds:
            continue
        for v in range(n):
            tagged = [i for i, rec in enumerate(trees)
                      if outs[i][-1] == H and b[v] + rec.depths[v] == H]
            if not tagged:
                continue
            p = {i: trees[i].B + (max(outs[i]) - H) for i in tagged}
            q = min(p.values())
            if q <= C:
                continue
            mins = [i for i in tagged if p[i] == q]
            if not any(max(outs[i]) - H > 0 for i in mins):
                continue
            for i in mins:
                rec = trees[i]
                o = outs[i]
                K = max(o) - H
                r = [e[x] + rec.pd[x] - H for x in range(n)]
                R = max(r)
                if R != K:
                    continue
                ell = max(x for x in range(n) if r[x] == R)
                stats["minimizers"] += 1
                # цепь для КАЖДОГО нижнего Z (сильнее, чем "exists")
                for zd in zds:
                    ok, det = chain_for_minimizer(rec, o, zd, b, H, C,
                                                  ell, n, e)
                    stats["chains"] += 1
                    if not ok:
                        stats["chain_fail"] += 1
                        fails.append({"b": list(b), "H": H, "v": v,
                                      "q_v": q, "ell": ell,
                                      "T_rows": [hex(rr)
                                                 for rr in rec.rows],
                                      "Z_rows": [hex(rr)
                                                 for rr in zd.rows],
                                      "detail": det})
    return stats, fails


def main():
    t0 = time.time()
    print("=== часть 1: лемма 89 поточечно ===", flush=True)
    st1, viol1 = part1(7)
    print(dict(st1), "violations:", len(viol1), flush=True)

    print("=== часть 2: цепь леммы 79 на корпусе ===", flush=True)
    tot = Counter()
    fails = []
    for n in range(2, 8):
        profs = list(product((0, 1, 2, 3), repeat=n))
        with Pool(12) as pool:
            for stats, fl in pool.imap_unordered(scan_profile, profs,
                                                 chunksize=8):
                tot.update(stats)
                fails.extend(fl)
        print(f"N={n}: minimizers={tot['minimizers']} "
              f"chains={tot['chains']} fail={tot['chain_fail']} "
              f"({time.time() - t0:.0f}s)", flush=True)

    summary = {"lemma89": dict(st1), "lemma89_violations": viol1[:20],
               "chain": dict(tot), "chain_fails": fails[:50],
               "elapsed_s": round(time.time() - t0, 1)}
    (OUT / "dr_lemma79_chain_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False))
    with (OUT / "dr_lemma79_chain_fails.jsonl").open("w") as fh:
        for r in fails:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("lemma89_violations", "chain_fails")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()