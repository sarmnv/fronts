"""Серии G/H: перенос H-min на n=8,12 и уровень плато.

G: фон 0, дробный вход +1/2:
   n=8: синглы v=0..7 + все пары; n=12: синглы v=0..11 + все пары.
H: n=10, дробный вход +1/2 на v=9, разные целые фоны
   (uniform, одиночный всплеск, случайные) — для формулы уровня плато.

Записи хранят все пороги и все точки зоны (решётка + промежуточные),
чтобы проверять кандидатные формулы. Результаты — в
intermediate_exp_results_ghi.json (своя база: схема записи расширена).
"""
import json
import math
import random
import sys
import time
from fractions import Fraction
from pathlib import Path

import fronts

OUT = Path(__file__).resolve().parent / "intermediate_exp_results_ghi.json"


def rec(series, tag, a):
    t = time.time()
    fr = fronts.build_exact_front(a, timeout_s=30)
    th = fronts.thresholds
    f_val, d_eq, d_rip = th.snir_f(a), th.d_eq(a), th.d_ripple(a)
    zone, inter = [], []
    for p in sorted(fr.points, key=lambda p: p.D):
        D, size = p.D, p.size
        if d_eq <= D <= d_rip:
            entry = dict(D=str(D), size=size, certified=bool(p.certified))
            zone.append(entry)
            if (D - d_eq).denominator != 1:
                entry = dict(entry, formula=math.ceil(f_val - D),
                             viol=bool(size > math.ceil(f_val - D)))
                inter.append(entry)
    return dict(series=series, tag=tag, profile=[str(x) for x in a],
                n=len(a), n_frac=sum(1 for x in a if x.denominator != 1),
                d_min=str(th.d_min(a)), d_eq=str(d_eq), d_rip=str(d_rip),
                c_max=th.c_max(a), f=str(f_val),
                complete=bool(fr.complete), zone=zone, intermediate=inter,
                seconds=round(time.time() - t, 2))


def gen():
    profs = []
    for n in (8, 12):
        for v in range(n):
            a = [Fraction(0)] * n
            a[v] += Fraction(1, 2)
            profs.append(("G", f"n={n},single,v={v}", a))
        for u in range(n):
            for v in range(u + 1, n):
                a = [Fraction(0)] * n
                a[u] += Fraction(1, 2)
                a[v] += Fraction(1, 2)
                profs.append(("G", f"n={n},pair,u={u},v={v}", a))
    # H: n=10, v=9
    n, half = 10, Fraction(1, 2)
    for c in range(5):
        a = [Fraction(c)] * n
        a[-1] += half
        profs.append(("H", f"unif,c={c}", a))
    for k in (0, 3, 6):
        for t in (2, 5):
            a = [Fraction(0)] * n
            a[k] = Fraction(t)
            a[-1] += half
            profs.append(("H", f"spike,k={k},t={t}", a))
    for seed in range(20):
        rng = random.Random(100 + seed)
        a = [Fraction(rng.randint(0, 4)) for _ in range(n)]
        a[-1] += half
        profs.append(("H", f"rand,seed={seed}", a))
    return profs


def main():
    results = json.loads(OUT.read_text()) if OUT.exists() else []
    done = {(r["series"], r["tag"]) for r in results}
    profs = [p for p in gen() if (p[0], p[1]) not in done]
    print(f"к прогону: {len(profs)}", flush=True)
    for i, (series, tag, a) in enumerate(profs):
        t = time.time()
        try:
            r = rec(series, tag, a)
        except Exception as e:  # noqa: BLE001
            r = dict(series=series, tag=tag, profile=[str(x) for x in a],
                     error=repr(e), seconds=round(time.time() - t, 2))
        results.append(r)
        OUT.write_text(json.dumps(results, indent=1))
        inter = r.get("intermediate", [])
        print(f"[{i+1}/{len(profs)}] {series} {tag}: {r['seconds']}s "
              f"inter={len(inter)} viol={sum(p['viol'] for p in inter)} "
              f"complete={r.get('complete')}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
