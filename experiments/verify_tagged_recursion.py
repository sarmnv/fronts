"""Дифференциальная сверка tagged-автомата против сертифицированных данных.

Ground truth: сертифицированные размеры db + серий A-H (witness-DP,
build_exact_front). Для каждой промежуточной точки (a, D) n <= 10:
  tagged-автомат принимает ("D",1) на H  <=>  r = 0  <=>  size == C.
Проверяются обе стороны: ложные отказы (пропущенные r=0) и ложные
принятия (принятые r>=1, включая контрпример (3,2,1,1,3/2,3), D=11/2).
"""
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

from fronts.thresholds import snir_f
from tagged_equality import r0_tagged, round_profile, TaggedEqualityAutomaton
from verify_r1_structure import collect_r1_points

ROOT = Path(__file__).resolve().parent.parent


def collect_r0_points():
    """Все формульные точки (size == C) n<=10 из db и серий."""
    pts = []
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
                C = math.ceil(snir_f(a) - D)
                if size == C:
                    pts.append((a, D, size, f"db:{f.stem[:6]}"))
    for name in ("intermediate_exp_results.json",
                 "intermediate_exp_results_ghi.json"):
        for r in json.loads((ROOT / "experiments" / name).read_text()):
            if "error" in r:
                continue
            a = tuple(Fraction(x) for x in r["profile"])
            if len(a) > 10:
                continue
            for pnt in r["intermediate"]:
                D, size = Fraction(pnt["D"]), pnt["size"]
                C = math.ceil(snir_f(a) - D)
                if size == C:
                    pts.append((a, D, size, f"{r['series']}:{r['tag'][:16]}"))
    return pts


def main():
    t0 = time.time()
    r0 = collect_r0_points()
    r1 = collect_r1_points()
    print(f"r=0 точек: {len(r0)}, r=1 точек: {len(r1)}")

    false_reject = []
    false_accept = []
    slow = []
    for a, D, size, label in r0:
        t1 = time.time()
        ans, auto = r0_tagged(a, D)
        dt = time.time() - t1
        if dt > 5:
            slow.append((dt, label, D, auto.states_seen))
        if not ans:
            false_reject.append((label, a, D))
            print(f"FALSE REJECT {label} D={D} "
                  f"a={tuple(str(x) for x in a)}", flush=True)
    print(f"r=0 прогон: {time.time()-t0:.0f}s, ложных отказов: "
          f"{len(false_reject)}", flush=True)

    for a, D, size, label in r1:
        t1 = time.time()
        ans, auto = r0_tagged(a, D)
        dt = time.time() - t1
        if dt > 5:
            slow.append((dt, label, D, auto.states_seen))
        if ans:
            false_accept.append((label, a, D))
            print(f"FALSE ACCEPT {label} D={D} "
                  f"a={tuple(str(x) for x in a)}", flush=True)
    print(f"r=1 прогон: {time.time()-t0:.0f}s, ложных принятий: "
          f"{len(false_accept)}", flush=True)

    # контрпример §8b: r=1, tagged-автомат обязан отвергнуть
    a_ce = tuple(Fraction(x) for x in ("3", "2", "1", "1", "3/2", "3"))
    ans, auto = r0_tagged(a_ce, Fraction(11, 2))
    print(f"контрпример (3,2,1,1,3/2,3) D=11/2: "
          f"{'ПРИНЯТ (ошибка!)' if ans else 'отвергнут (верно)'}")
    if ans:
        false_accept.append(("counterexample", a_ce, Fraction(11, 2)))

    if slow:
        print("медленные точки (>5s):")
        for dt, label, D, st in sorted(slow, reverse=True)[:10]:
            print(f"  {dt:.1f}s {label} D={D} states={st}")

    print(f"\nитог: {len(r0) - len(false_reject)}/{len(r0)} r=0 принято, "
          f"{len(r1) - len(false_accept)}/{len(r1)} r=1 отвергнуто, "
          f"время {time.time()-t0:.0f}s")
    return 0 if not false_reject and not false_accept else 1


if __name__ == "__main__":
    sys.exit(main())
