"""Серии E и F: два дробных входа и плато при неоднородном фоне.

E: n=10, фон 0, дробные входы (+1/2) на парах позиций (u,v) — все C(10,2)=45.
F: дробный вход +1/2 на последней позиции (v=9), фон неоднородный:
   возрастающая/убывающая рампа, случайные целые, рампа+сдвиг.
Результаты дописываются в intermediate_exp_results.json.
"""
import json
import math
import random
import sys
import time
from fractions import Fraction
from pathlib import Path

import fronts

OUT = Path(__file__).resolve().parent / "intermediate_exp_results.json"


def rec(series, tag, a):
    t = time.time()
    fr = fronts.build_exact_front(a, timeout_s=25)
    th = fronts.thresholds
    f_val, d_eq, d_rip = th.snir_f(a), th.d_eq(a), th.d_ripple(a)
    inter = []
    for p in sorted(fr.points, key=lambda p: p.D):
        D, size = p.D, p.size
        if d_eq < D <= d_rip and (D - d_eq).denominator != 1:
            inter.append(dict(D=str(D), size=size, certified=bool(p.certified),
                              formula=math.ceil(f_val - D),
                              viol=bool(size > math.ceil(f_val - D))))
    return dict(series=series, tag=tag, profile=[str(x) for x in a],
                n_frac=sum(1 for x in a if x.denominator != 1),
                d_eq=str(d_eq), d_rip=str(d_rip), f=str(f_val),
                complete=bool(fr.complete), intermediate=inter,
                seconds=round(time.time() - t, 2))


def gen():
    profs = []
    for u in range(10):
        for v in range(u + 1, 10):
            a = [Fraction(0)] * 10
            a[u] += Fraction(1, 2)
            a[v] += Fraction(1, 2)
            profs.append(("E", f"u={u},v={v}", a))
    n = 10
    half = Fraction(1, 2)
    ramps = {
        "inc_ramp": [Fraction(i) for i in range(n)],
        "dec_ramp": [Fraction(n - 1 - i) for i in range(n)],
        "inc_half_ramp": [Fraction(i, 2) for i in range(n)],
        "step3": [Fraction(3 * (i % 2)) for i in range(n)],
    }
    for name, bg in ramps.items():
        a = bg[:]
        a[-1] += half
        profs.append(("F", f"{name},v=9", a))
    for seed in range(6):
        rng = random.Random(seed)
        a = [Fraction(rng.randint(0, 4)) for _ in range(n)]
        a[-1] += half
        profs.append(("F", f"rand,seed={seed},v=9", a))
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
              f"inter={len(inter)} viol={sum(p['viol'] for p in inter)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
