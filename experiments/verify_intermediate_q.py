"""Верификация q-гипотезы (constructors/intermediate_q.py) на новых профилях.

Гипотеза: s_=(D) = q(a,D) для промежуточных D; валидация авторов —
исчерпывающая на N=6..8. Здесь проверяем против СЕРТИФИЦИРОВАННЫХ фронтов:

  A) db/exact (complete) с n <= 10 — сертифицированные точки из базы;
  B) все complete-профили из intermediate_exp_results.json (n=10, серии A-F);
  C) свежие случайные профили n=9 (трети) и n=10 (четверти) — фронт строится
     build_exact_front на месте (сертифицирован), профили раньше нигде не
     использовались.

Для каждого профиля: множество {(D, size)} от intermediate_q_points
сравнивается с {(D, size)} сертифицированных промежуточных точек
(существование + размер, в обе стороны).
"""
import json
import math
import random
import sys
import time
from fractions import Fraction
from pathlib import Path

import fronts
from fronts.constructors.intermediate_q import intermediate_q_points

ROOT = Path(__file__).resolve().parent.parent


def certified_intermediate_from_points(a, pts):
    """pts: iterable (D, size). Возвращает {D: size} промежуточных точек."""
    th = fronts.thresholds
    d_eq, d_rip = th.d_eq(a), th.d_ripple(a)
    out = {}
    for D, size in pts:
        if d_eq < D <= d_rip and (D - d_eq).denominator != 1:
            out[D] = size
    return out


def q_points(a):
    pts = intermediate_q_points(a, max_n=12)
    return {p.D: p.size for p in pts}


def check(a, cert, label, results):
    t = time.time()
    try:
        q = q_points(a)
    except Exception as e:  # noqa: BLE001
        results.append(dict(label=label, profile=[str(x) for x in a],
                            error=repr(e)))
        print(f"  {label}: ERROR {e!r}", flush=True)
        return
    dt = time.time() - t
    missing = {D: s for D, s in cert.items() if D not in q}       # q не дал точку
    extra = {D: s for D, s in q.items() if D not in cert}         # q дал лишнюю
    mismatch = {D: (cert[D], q[D]) for D in cert.keys() & q.keys()
                if cert[D] != q[D]}
    ok = not (missing or extra or mismatch)
    results.append(dict(label=label, profile=[str(x) for x in a],
                        n_cert=len(cert), n_q=len(q), ok=ok,
                        missing={str(k): v for k, v in missing.items()},
                        extra={str(k): v for k, v in extra.items()},
                        mismatch={str(k): v for k, v in mismatch.items()},
                        seconds=round(dt, 2)))
    mark = "OK " if ok else "FAIL"
    print(f"  [{mark}] {label}: cert={len(cert)} q={len(q)} "
          f"miss={len(missing)} extra={len(extra)} mism={len(mismatch)} "
          f"({dt:.1f}s)", flush=True)
    if mismatch:
        for D, (c, s) in list(mismatch.items())[:5]:
            print(f"        D={D}: cert={c} q={s}", flush=True)


def main():
    results = []
    # ---------- A) db/exact, n <= 10
    print("== A) db/exact, n<=10 ==", flush=True)
    for f in sorted((ROOT / "db" / "exact").glob("n*/*.json")):
        rec = json.loads(f.read_text())
        if not rec["complete"]:
            continue
        a = tuple(Fraction(x) for x in rec["profile"])
        if len(a) > 10:
            continue
        cert = certified_intermediate_from_points(
            a, [(Fraction(p["D"]), p["size"]) for p in rec["points"]])
        if not cert:
            continue
        check(a, cert, f"db:{f.parent.name}/{f.stem[:8]}", results)

    # ---------- B) экспериментальные серии A-F
    print("== B) серии A-F (n=10) ==", flush=True)
    exp = json.loads((ROOT / "experiments" /
                      "intermediate_exp_results.json").read_text())
    for r in exp:
        if "error" in r or not r.get("complete"):
            continue
        a = tuple(Fraction(x) for x in r["profile"])
        cert = {Fraction(p["D"]): p["size"] for p in r["intermediate"]}
        if not cert:
            continue
        check(a, cert, f"exp:{r['series']}:{r['tag']}", results)

    # ---------- C) свежие профили
    print("== C) свежие случайные профили ==", flush=True)
    rng = random.Random(20261128)
    fresh = []
    for i in range(8):
        a = tuple(Fraction(rng.choice((0, "1/3", "2/3", 1, 2)))
                  for _ in range(9))
        fresh.append((f"fresh9_thirds#{i}", a))
    for i in range(8):
        a = tuple(Fraction(rng.choice((0, "1/4", "1/2", "3/4", 1, 2, 3)))
                  for _ in range(10))
        fresh.append((f"fresh10_quarters#{i}", a))
    for label, a in fresh:
        if all(x.denominator == 1 for x in a):
            continue
        t = time.time()
        fr = fronts.build_exact_front(a, timeout_s=30)
        if not fr.complete:
            print(f"  {label}: фронт неполный, пропуск ({time.time()-t:.0f}s)",
                  flush=True)
            continue
        cert = certified_intermediate_from_points(
            a, [(p.D, p.size) for p in fr.points])
        if not cert:
            print(f"  {label}: нет промежуточных точек", flush=True)
            continue
        check(a, cert, label, results)

    out = ROOT / "experiments" / "verify_intermediate_q_results.json"
    out.write_text(json.dumps(results, indent=1))
    n_ok = sum(1 for r in results if r.get("ok"))
    n_fail = sum(1 for r in results if r.get("ok") is False)
    n_err = sum(1 for r in results if "error" in r)
    print(f"\nИТОГО: ok={n_ok} FAIL={n_fail} errors={n_err}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
