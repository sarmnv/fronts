"""Лемма 54: разложение лишнего repair-бюджета gamma - K = h + tau + z.

Корпус: 20 tight q-минимизаторов SharedCutRepair с K=2, gamma=3
(dr_shared_cut.jsonl, no_K_repair) + регрессия на 85 ремонтируемых
(gamma=K=2: все три компоненты обязаны быть нулевыми).

Для каждого случая по сырым rows заново: q-минимальность, gamma, R=K,
последний максимум l = max{x: o_x(T)=E_T}; для КАЖДОГО оптимального
repair M (все наборы X размера gamma):
  h   = H - o_l(M)                      (overshoot)
  tau = cost(M[0..l]) + o_l(M) - f(b[0..l])   (residual prefix slack)
  z   = gamma - k_l                     (ячейки после l)
  проверка h+tau+z == gamma-K, все >= 0.
MinS-Rep: является ли T минимизатором S суммарного excess среди всех
q-минимизаторов класса; если да и gamma>K -> кандидат в контрпримеры;
иначе сохранить обмен к S с меньшим S и gamma(S) <= K_S.

Run: .venv/bin/python -u experiments/eval/dr_lemma54.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path("/home/work/DSE/fronts")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments/eval"))

import dr_core as dr
from dr_locked_shared_scan import TreeRec, e_prefix
from dr_promotion_unitorder import tree_from_rows

OUT = ROOT / "experiments/eval/intermediate_pilot"


def prefix_cost(rows, l):
    return sum(r.bit_count() - 1 for r in rows[:l + 1])


def analyze_case(rec, oracle_cache):
    b = tuple(rec["b"])
    H, v, C, q = rec["H"], rec["v"], rec["C"], rec["q_v"]
    n = len(b)
    if b not in oracle_cache:
        oracle_cache[b] = dr.ProfileOracle(b)
    orc = oracle_cache[b]
    mins, qq = orc.minimizers(H, v)
    assert qq == q, (qq, q)
    rows_T = tuple(int(h, 16) for h in rec["rows"])
    e = e_prefix(b)
    f_pref = [2 * x + e[x] for x in range(n)]

    # минимизатор T
    me = next(m for m in mins if m.rows == rows_T)
    t_T = tree_from_rows(rows_T, n)
    recT = TreeRec(t_T, n)
    o_T = dr.eval_int(rows_T, b)[1]
    E_T = max(o_T)
    l = max(x for x in range(n) if o_T[x] == E_T)
    R = max(0, max(e[x] + recT.pd[x] - H for x in range(n)))
    K = me.K
    assert me.gamma is not None, me.gamma
    assert R == K, (R, K)   # tight

    # все оптимальные repairs
    decomp = []
    for X in me.repairs:
        cells = set((y, x) for x, r in enumerate(rows_T)
                    for y in range(x + 1) if (r >> y) & 1)
        for (x, y) in X:
            cells.add((y, x))
        rows_M = dr.cells_to_rows(cells, n)
        cost_M = sum(r.bit_count() - 1 for r in rows_M)
        assert cost_M == recT.B + me.gamma
        _, o_M = dr.eval_int(rows_M, b)
        assert max(o_M) <= H
        h = H - o_M[l]
        k_l = sum(1 for (x, y) in X if x <= l)
        z = me.gamma - k_l
        tau = prefix_cost(rows_M, l) + o_M[l] - f_pref[l]
        assert h >= 0 and tau >= 0 and z >= 0, (h, tau, z)
        assert h + tau + z == me.gamma - K, (h, tau, z, me.gamma, K)
        decomp.append({"X": [list(c) for c in X], "h": h, "tau": tau,
                       "z": z, "k_l": k_l, "o_l_M": o_M[l],
                       "rows_M": [hex(r) for r in rows_M]})

    # MinS-Rep: S-минимальность среди q-минимизаторов
    S_me = me.S
    S_min = min(m.S for m in mins)
    is_S_min = (S_me == S_min)
    exchange = None
    if not is_S_min:
        better = [m for m in mins if m.S < S_me
                  and m.gamma is not None and m.gamma <= m.K]
        if better:
            s = min(better, key=lambda m: m.S)
            # первый различающийся prefix канонических rows
            fdp = next((i for i in range(n)
                        if s.rows[i] != rows_T[i]), None)
            exchange = {"tree_S": s.tree, "S_S": s.S, "K_S": s.K,
                        "gamma_S": s.gamma,
                        "rows_S": [hex(r) for r in s.rows],
                        "repairs_S": [[list(c) for c in X]
                                      for X in s.repairs[:4]],
                        "first_diff_row": fdp}
    return {"b": list(b), "H": H, "v": v, "C": C, "q_v": q,
            "tree": rec["tree"], "rows_T": [hex(r) for r in rows_T],
            "K": K, "R": R, "gamma": me.gamma, "S_T": S_me,
            "ell": l, "E_T": E_T,
            "n_repairs": len(decomp), "decomp": decomp,
            "signatures": sorted({(d["h"], d["tau"], d["z"])
                                  for d in decomp}),
            "S_min_of_class": S_min, "is_S_minimizer": is_S_min,
            "exchange_to_smaller_S": exchange}


def main():
    t0 = time.time()
    cuts = [json.loads(l) for l in open(OUT / "dr_shared_cut.jsonl")]
    hard = [r for r in cuts if r["analysis"].get("no_K_repair")]
    easy = [r for r in cuts if not r["analysis"].get("no_K_repair")]
    print(f"hard (gamma=3>K=2): {len(hard)}; easy (gamma=K): {len(easy)}")
    cache = {}
    out_hard = [analyze_case(r, cache) for r in hard]
    out_easy = [analyze_case(r, cache) for r in easy]
    # регрессия: у ремонтируемых все компоненты нулевые
    bad = [o for o in out_easy
           if any(sig != (0, 0, 0) for sig in o["signatures"])]
    print(f"регрессия gamma=K: ненулевых сигнатур у {len(bad)}/{len(out_easy)}")
    sig_all = Counter(sig for o in out_hard for sig in o["signatures"])
    print("сигнатуры (h,tau,z) на hard:", dict(sig_all))
    s_min_hard = [o for o in out_hard if o["is_S_minimizer"]]
    print(f"S-минимизаторов среди hard: {len(s_min_hard)} "
          f"(кандидаты в контрпримеры MinS-Rep)")
    with_exch = [o for o in out_hard if o["exchange_to_smaller_S"]]
    print(f"с обменом к меньшему S: {len(with_exch)}/{len(out_hard)}")
    json.dump({"hard": out_hard, "easy_regression_bad": len(bad)},
              open(OUT / "dr_lemma54.json", "w"), ensure_ascii=False,
              indent=1)
    print(f"elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
