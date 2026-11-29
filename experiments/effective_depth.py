"""Эффективная глубина rho_chi(H): верификация механизма торга.

Для каждой промежуточной точки (a, D):
  H = floor(D), b_v = ceil(a_v - D) + H, chi = {v : D - a_v целое},
  C = ceil(f(a) - D), h* = 2N-2-C.
Перебор деревьев: фильтр D_T(b) == H и tagged (exists v in chi:
b_v + d_T(v) == H). Для каждого: K_T = ceil(E_b - H), l_T = d_T(0) - K_T.
  rho = max l_T;  предсказание q = C + h* - rho.
Сверка с сертифицированным size. Дополнительно:
  - проверка d_T(0) <= h* для tagged-деревьев (arrival-Snir);
  - Парето-фронт (d_T(0), min K_T);
  - rho(H) по зоне для синглов (ожидание: 2 для v=N-1, 4 для N-2, 6 для N-3);
  - пары: rho_S vs max rho_singleton;
  - декомпозиция дефекта у минимизатора.
"""
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

from fronts.constructors.intermediate_q import (
    _gen_shapes, _level, _cells, _canonical_rows,
)
from fronts.cellmap.model import evaluate_rows
from fronts.thresholds import snir_f

ROOT = Path(__file__).resolve().parent.parent
SHAPES = {}


def shapes(n):
    if n not in SHAPES:
        SHAPES[n] = _gen_shapes(0, n - 1)
    return SHAPES[n]


def leaf_depths(sh, lo, hi, d, out):
    if sh is None:
        out[lo] = d
        return
    k, l, r = sh
    leaf_depths(l, lo, k - 1, d + 1, out)
    leaf_depths(r, k, hi, d + 1, out)


def analyze_point(a, D):
    """-> dict с rho, q_pred, парето, флагом snir-нарушения."""
    n = len(a)
    H = math.floor(D)
    b = tuple((av - D).__ceil__() + H for av in a)
    chi = {v for v in range(n) if (D - a[v]).denominator == 1}
    C = math.ceil(snir_f(a) - D)
    h_star = 2 * n - 2 - C
    lc, cc = {}, {}
    minK = {}                # d_T(0) -> min K_T
    snir_viol = 0
    n_tagged = 0
    for sh in shapes(n):
        if _level(sh, b, 0, n - 1, lc) != H:
            continue
        depths = {}
        leaf_depths(sh, 0, n - 1, 0, depths)
        if not any(b[v] + depths[v] == H for v in chi):
            continue
        n_tagged += 1
        d0 = depths[0]
        if d0 > h_star:
            snir_viol += 1
        # отсечение: l_T <= d0; если уже не улучшить — K не считаем
        cur_rho = max((dd - kk for dd, kk in minK.items()), default=-10**9)
        if d0 <= cur_rho:
            continue
        cells = _cells(sh, 0, n - 1, cc)
        rows = _canonical_rows(cells, n)
        cost, outputs, _ = evaluate_rows(rows, b)
        K = math.ceil(max(outputs) - H)
        if d0 not in minK or K < minK[d0]:
            minK[d0] = K
    rho = max((d0 - K for d0, K in minK.items()), default=None)
    # минимизатор: (h* - d0) + K при l = rho
    decomp = None
    if rho is not None:
        d0_best = max(d0 for d0, K in minK.items() if d0 - K == rho)
        decomp = (h_star - d0_best, minK[d0_best])
    return dict(C=C, h_star=h_star, rho=rho, n_tagged=n_tagged,
                snir_viol=snir_viol, minK={str(k): v for k, v in minK.items()},
                q_pred=(C + h_star - rho if rho is not None else None),
                decomp=decomp)


def main():
    out_path = ROOT / "experiments" / "effective_depth_results.json"
    results = []
    t0 = time.time()

    def run(a, D, size, label, group):
        rec = analyze_point(a, D)
        rec.update(label=label, group=group, D=str(D), size=size,
                   match=(rec["q_pred"] == size))
        results.append(rec)
        if not rec["match"]:
            print(f"  MISMATCH {label} D={D}: q_pred={rec['q_pred']} "
                  f"size={size} rho={rec['rho']} h*={rec['h_star']}",
                  flush=True)

    # 1) все n<=10 точки db + серий (общая проверка q = C + h* - rho)
    for f in sorted((ROOT / "db" / "exact").glob("n*/*.json")):
        rec = json.loads(f.read_text())
        if not rec["complete"]:
            continue
        a = tuple(Fraction(x) for x in rec["profile"])
        if len(a) > 10:
            continue
        th = {k: Fraction(v) for k, v in rec["thresholds"].items()}
        for pnt in rec["points"]:
            D, size = Fraction(pnt["D"]), pnt["size"]
            if th["d_eq"] < D <= th["d_ripple"] \
                    and (D - th["d_eq"]).denominator != 1:
                run(a, D, size, f"db:{f.stem[:6]}", "db")

    for name in ("intermediate_exp_results.json",
                 "intermediate_exp_results_ghi.json"):
        for r in json.loads((ROOT / "experiments" / name).read_text()):
            if "error" in r:
                continue
            a = tuple(Fraction(x) for x in r["profile"])
            if len(a) > 10:
                continue
            grp = r["series"]
            for pnt in r["intermediate"]:
                run(a, Fraction(pnt["D"]), pnt["size"],
                    f"{grp}:{r['tag'][:16]}", grp)
        out_path.write_text(json.dumps(results, indent=1))
        print(f"...{name} done ({time.time()-t0:.0f}s)", flush=True)

    out_path.write_text(json.dumps(results, indent=1))
    n_ok = sum(1 for r in results if r["match"])
    print(f"\nточек: {len(results)}, q_pred == size: {n_ok}, "
          f"расхождений: {len(results) - n_ok}")
    print(f"snir-нарушений (d_T(0) > h* у tagged): "
          f"{sum(r['snir_viol'] for r in results)}")
    print(f"время: {time.time()-t0:.0f}s")

    # 2) rho(H) для синглов: сводка по группе B/D (плато-скан)
    print("\n== rho по зоне для синглов (серии B, D) ==")
    from collections import defaultdict
    by = defaultdict(list)
    for r in results:
        if r["group"] in ("B", "D"):
            by[r["label"]].append((r["D"], r["rho"], r["size"]))
    for lbl in sorted(by):
        pts = sorted(by[lbl], key=lambda t: Fraction(t[0]))
        print(f"  {lbl:>24}: " + " ".join(f"{d}:rho={rho}" for d, rho, s in pts))

    # 3) пары: rho vs max синглов (серия E, фон 0)
    print("\n== пары (серия E): rho vs max rho синглов ==")
    singles = {}
    for r in results:
        if r["group"] == "B" and r["label"].startswith("B:bg=0"):
            v = int(r["label"].split("v=")[1])
            singles.setdefault(v, []).append(r["rho"])
    sing_rho = {v: max(x for x in rs if x is not None)
                for v, rs in singles.items() if any(x is not None for x in rs)}
    bad_pairs = 0
    for r in results:
        if r["group"] == "E" and r["rho"] is not None:
            u, v = (int(x.split("=")[1]) for x in r["label"][2:].split(","))
            pred = max(sing_rho.get(u, -99), sing_rho.get(v, -99))
            if r["rho"] != pred:
                bad_pairs += 1
                if bad_pairs <= 8:
                    print(f"  {r['label']} D={r['D']}: rho={r['rho']} "
                          f"max-sing={pred}")
    print(f"  расхождений rho_S != max rho: {bad_pairs}")


if __name__ == "__main__":
    sys.exit(main())
