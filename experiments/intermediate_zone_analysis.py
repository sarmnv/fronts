"""Анализ промежуточных точек зоны равенства по базе db/.

Для каждой complete-записи exact-фронта определяем зоны по порогам
(без пересчёта): intermediate = D в (d_eq, d_ripple], не на решётке d_eq+j.
Для каждой intermediate-точки сравниваем size с size предыдущей
достижимой точки и собираем признаки профиля.
"""
import json
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "db" / "exact"


def zone(D, th):
    d_eq, d_rip = th["d_eq"], th["d_ripple"]
    if D < d_eq:
        return "deficiency"
    if D <= d_rip:
        j = D - d_eq
        return "equality" if j.denominator == 1 else "intermediate"
    return "tail"


def profile_features(a):
    n = len(a)
    span = max(a) - min(a)
    e_min = max(a[0], max((av - i + 1 for i, av in enumerate(a)), default=Fraction(0)))
    frac = sorted({x - int(x) for x in a})
    int_a = all(x.denominator == 1 for x in a)
    # монотонность
    mono = all(a[i] <= a[i + 1] for i in range(n - 1))
    # равномерный шаг
    steps = {a[i + 1] - a[i] for i in range(n - 1)}
    uniform = len(steps) == 1
    return dict(n=n, span=span, e_min=e_min, fracs=frac, integer=int_a,
                monotone=mono, uniform_step=uniform,
                n_distinct=len(set(a)))


rows = []
for f in sorted(ROOT.glob("n*/*.json")):
    rec = json.loads(f.read_text())
    if not rec["complete"]:
        continue
    a = [Fraction(x) for x in rec["profile"]]
    th = {k: (Fraction(v) if k != "c_max" else int(v))
          for k, v in rec["thresholds"].items()}
    pts = [(Fraction(p["D"]), p["size"], p["source"]) for p in rec["points"]]
    pts.sort()
    feats = profile_features(a)
    for i, (D, size, src) in enumerate(pts):
        z = zone(D, th)
        if z != "intermediate":
            continue
        prev_D, prev_size, prev_src = pts[i - 1]
        nxt_D, nxt_size, nxt_src = pts[i + 1] if i + 1 < len(pts) else (None, None, None)
        rows.append(dict(
            file=f.name, profile=rec["profile"], **feats,
            D=D, size=size, src=src,
            prev_D=prev_D, prev_size=prev_size,
            eq_prev=(size == prev_size),
            eq_next=(nxt_size is not None and size == nxt_size),
            j_left=(D - th["d_eq"]),  # расстояние от последней точки решётки слева
        ))

print(f"intermediate-точек всего: {len(rows)}")
if not rows:
    raise SystemExit

eq = [r for r in rows if r["eq_prev"]]
neq = [r for r in rows if not r["eq_prev"]]
print(f"size == size(prev): {len(eq)}  ({100*len(eq)/len(rows):.1f}%)")
print(f"size != size(prev): {len(neq)}")

print("\n== точки, где size != size(prev) ==")
for r in neq:
    print(f"  n={r['n']:2d} D={str(r['D']):>6} size={r['size']} prev={r['prev_size']} "
          f"eq_next={r['eq_next']} int={r['integer']} span={r['span']} "
          f"prof={r['profile']}")

print("\n== разбивка eq_prev по признакам ==")
for key in ("integer", "monotone", "uniform_step", "n"):
    groups = {}
    for r in rows:
        groups.setdefault(r[key], []).append(r["eq_prev"])
    print(f"  {key}:")
    for k in sorted(groups):
        g = groups[k]
        print(f"    {str(k):>6}: {sum(g)}/{len(g)} = {100*sum(g)/len(g):.0f}%")

print("\n== распределение j_left (D - d_eq) ==")
from collections import Counter
c = Counter((str(r["j_left"]), r["eq_prev"]) for r in rows)
for (j, e), cnt in sorted(c.items(), key=lambda x: (Fraction(x[0][0]), x[0][1])):
    print(f"  j_left={j:>5} eq_prev={e}: {cnt}")

print("\n== размеры дробных частей (fr_filter) ==")
c2 = Counter((tuple(str(x) for x in r["fracs"]), r["eq_prev"]) for r in rows)
for (fr, e), cnt in sorted(c2.items(), key=lambda x: -x[1])[:25]:
    print(f"  fracs={fr} eq_prev={e}: {cnt}")
