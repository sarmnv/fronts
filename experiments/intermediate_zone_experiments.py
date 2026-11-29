"""Эксперименты: промежуточные точки зоны равенства vs структура профиля.

Серия A: n=10, контролируемое число дробных входов k=1..8 (фон случайный
         целый 0..4, у k позиций +1/2), 5 сидов на k.
Серия B: n=10, ровно один дробный вход 1/2 на позиции v=0..9, фон 0 или 2.
Серия C: арифметические рампы a_v = start + v*step (монотонные и
         перемешанные), step ∈ {1/2, 1/3, 1/4, 2/3, 3/2}.

Результаты — JSON со всеми точками и признаками, инкрементально.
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
TIMEOUT_S = 25


def gen_profiles():
    profs = []
    # серия A
    for k in range(1, 9):
        for seed in range(5):
            rng = random.Random(1000 * k + seed)
            a = [Fraction(rng.randint(0, 4)) for _ in range(10)]
            for v in rng.sample(range(10), k):
                a[v] += Fraction(1, 2)
            profs.append(("A", f"k={k},seed={seed}", a))
    # серия B
    for bg in (0, 2):
        for v in range(10):
            a = [Fraction(bg)] * 10
            a[v] = Fraction(bg) + Fraction(1, 2)
            profs.append(("B", f"bg={bg},v={v}", a))
    # серия C
    for step in (Fraction(1, 2), Fraction(1, 3), Fraction(1, 4),
                 Fraction(2, 3), Fraction(3, 2)):
        for start in (Fraction(0), Fraction(1, 4)):
            a = [start + v * step for v in range(10)]
            profs.append(("C", f"ramp,start={start},step={step}", a))
            rng = random.Random(hash((str(start), str(step))) % 10**6)
            b = a[:]
            rng.shuffle(b)
            profs.append(("C", f"shuffled,start={start},step={step}", b))
    return profs


def analyze(a, front):
    th = fronts.thresholds
    f_val = th.snir_f(a)
    d_eq = th.d_eq(a)
    d_rip = th.d_ripple(a)
    pts = sorted((p.D, p.size, p.certified) for p in front.points)
    out = []
    for D, size, cert in pts:
        if not (d_eq < D <= d_rip) or (D - d_eq).denominator == 1:
            continue
        formula = math.ceil(f_val - D)
        out.append(dict(D=str(D), size=size, certified=bool(cert),
                        formula=formula, viol=bool(size > formula)))
    return dict(d_eq=str(d_eq), d_rip=str(d_rip), f=str(f_val),
                complete=bool(front.complete), intermediate=out)


def main():
    results = []
    if OUT.exists():
        results = json.loads(OUT.read_text())
    done = {(r["series"], r["tag"]) for r in results}
    profs = gen_profiles()
    print(f"всего профилей: {len(profs)}, уже посчитано: {len(done)}", flush=True)
    t0 = time.time()
    for i, (series, tag, a) in enumerate(profs):
        if (series, tag) in done:
            continue
        t = time.time()
        try:
            front = fronts.build_exact_front(a, timeout_s=TIMEOUT_S)
            rec = dict(series=series, tag=tag, profile=[str(x) for x in a],
                       n_frac=sum(1 for x in a if x.denominator != 1),
                       **analyze(a, front))
        except Exception as e:  # noqa: BLE001
            rec = dict(series=series, tag=tag, profile=[str(x) for x in a],
                       error=repr(e))
        rec["seconds"] = round(time.time() - t, 2)
        results.append(rec)
        OUT.write_text(json.dumps(results, indent=1))
        nint = len(rec.get("intermediate", []))
        nviol = sum(p["viol"] for p in rec.get("intermediate", []))
        print(f"[{i+1}/{len(profs)}] {series} {tag}: {rec['seconds']}s "
              f"complete={rec.get('complete')} inter={nint} viol={nviol}", flush=True)
    print(f"готово за {time.time()-t0:.0f}с", flush=True)


if __name__ == "__main__":
    sys.exit(main())
