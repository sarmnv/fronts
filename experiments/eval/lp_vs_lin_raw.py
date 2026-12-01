"""LP против Lin-DP, точка за точкой, без зональных формул.

Для каждого профиля берётся полный набор задержек фронта (тот, что
выдаёт обычный сертифицированный фронт -- включая решётку и хвост), но
КАЖДАЯ точка считается заново одним методом:
  lin -- lin_candidate(exact=False/True) -- специализированный DP;
  lp  -- certified_budget_point / certified_point -- общий LP-оракул
         (с полным фолбэком).
Никаких формул решётки Снира, хвостового DP, tree_r0_witness, тождества
дефекта: "как будто про них ничего не знаем".

Использование: lp_vs_lin_raw.py [N ...]  (по умолчанию 8).
Результаты: out/lp_vs_lin_raw.json + таблица в stdout.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")
from fractions import Fraction as F

from fronts.build import build_budget_front, build_exact_front
from fronts.cellmap.model import evaluate_rows
from fronts.constructors.real_lin import lin_candidate
from fronts.charge_lp.exact_front import certified_point, \
    certified_budget_point
from fixed_profiles import integer_profiles, rational_profiles

OUT = Path("/home/work/DSE/fronts/experiments/eval/out/lp_vs_lin_raw.json")
PER_POINT_TIMEOUT_S = 60.0
LIN_MAX_CALLS = 3_000_000


def _delays(a, exact):
    """Полный набор задержек фронта (через обычный сертифицированный
    фронт -- только множество D, не значения)."""
    f = (build_exact_front if exact else build_budget_front)(a)
    return sorted({p.D for p in f.points})


def _lin_point(a, d, exact):
    t0 = time.perf_counter()
    r = lin_candidate(a, d, exact=exact, max_calls=LIN_MAX_CALLS)
    dt = time.perf_counter() - t0
    if r is None:
        return None, dt
    cost, outputs, _ = evaluate_rows(list(r[1]), a)
    ok = (cost == r[0] and (max(outputs) <= d if not exact
                            else max(outputs) == d))
    return (r[0] if ok else None), dt


def _lp_point(a, d, exact):
    t0 = time.perf_counter()
    if exact:
        rec = certified_point(a, d, timeout_s=PER_POINT_TIMEOUT_S)
    else:
        rec = certified_budget_point(a, d, timeout_s=PER_POINT_TIMEOUT_S)
    dt = time.perf_counter() - t0
    cost = rec.get("cost")
    return (F(cost) if cost is not None and float(cost) != float("inf")
            else None), dt


def run(quad, name, a, exact):
    delays = _delays(a, exact)
    lin_t = lp_t = 0.0
    lin_fail = lp_fail = 0
    mism = []
    for d in delays:
        v_lin, dt = _lin_point(a, d, exact)
        lin_t += dt
        if v_lin is None:
            lin_fail += 1
        v_lp, dt = _lp_point(a, d, exact)
        lp_t += dt
        if v_lp is None:
            lp_fail += 1
        if v_lin is not None and v_lp is not None and v_lin != v_lp:
            mism.append(str(d))
    row = {"quadrant": quad, "profile": name, "n": len(a),
           "points": len(delays),
           "lin_s": round(lin_t, 4), "lp_s": round(lp_t, 4),
           "lin_fail": lin_fail, "lp_fail": lp_fail,
           "mismatches": mism}
    print(f"{quad:18s} {name:10s} N={len(a):3d} pts={len(delays):3d} "
          f"lin={lin_t:8.3f}s (fail {lin_fail})  "
          f"lp={lp_t:8.3f}s (fail {lp_fail})  mismatch={len(mism)}",
          flush=True)
    return row


def main():
    ns = [int(x) for x in sys.argv[1:]] or [8]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(OUT.read_text()) if OUT.exists() else []
    done = {(r["quadrant"], r["profile"], r["n"]) for r in rows}
    for n in ns:
        for quad, exact, profs in (
                ("бюджет×integer", False, integer_profiles(n)),
                ("точный×integer", True, integer_profiles(n)),
                ("бюджет×rational", False, rational_profiles(n)),
                ("точный×rational", True, rational_profiles(n))):
            for name, a in profs.items():
                if (quad, name, n) not in done:
                    a = tuple(F(x) for x in a)
                    rows.append(run(quad, name, a, exact))
                    OUT.write_text(json.dumps(rows, indent=1))
    print("LP_VS_LIN_RAW_DONE", flush=True)


if __name__ == "__main__":
    main()
