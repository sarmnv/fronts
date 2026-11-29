"""Второй заход: точная формула вместо «prev».

Гипотеза H1: s_=(D) = ceil(f - D) для intermediate D  (продолжение формулы
зоны равенства). Проверяем по базе. Для точек-нарушений смотрим:
на сколько size больше формулы, какие признаки профиля.
Также смотрим плато: одинаковый ли size у соседних intermediate-точек
одного профиля.
"""
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "db" / "exact"

rows = []
per_profile = defaultdict(list)
for f in sorted(ROOT.glob("n*/*.json")):
    rec = json.loads(f.read_text())
    if not rec["complete"]:
        continue
    a = [Fraction(x) for x in rec["profile"]]
    th = {k: Fraction(v) for k, v in rec["thresholds"].items()}
    f_val, d_eq, d_rip = th["f"], th["d_eq"], th["d_ripple"]
    pts = sorted((Fraction(p["D"]), p["size"]) for p in rec["points"])
    sizes = {D: s for D, s in pts}
    order = [D for D, _ in pts]
    for i, (D, size) in enumerate(pts):
        if not (d_eq < D <= d_rip):
            continue
        if (D - d_eq).denominator == 1:
            continue  # точка решётки
        formula = math.ceil(f_val - D)
        prev_D = order[i - 1]
        r = dict(file=f.name, prof=rec["profile"], n=len(a), D=D, size=size,
                 formula=formula, diff=size - formula,
                 prev_D=prev_D, prev_size=sizes[prev_D],
                 eq_formula=(size == formula),
                 eq_prev=(size == sizes[prev_D]),
                 fracs=tuple(sorted({str(x - int(x)) for x in a})),
                 e_min=th["f"] - (2 * len(a) - 2),
                 c_max=th["c_max"], f=f_val, d_eq=d_eq, d_rip=d_rip,
                 # признаки «последний вход самый поздний» и т.п.
                 last_is_max=(a[-1] == max(a)))
        rows.append(r)
        per_profile[f.name].append(r)

print(f"intermediate-точек: {len(rows)}")
h1 = sum(r["eq_formula"] for r in rows)
print(f"H1 (size == ceil(f-D)): {h1}/{len(rows)} = {100*h1/len(rows):.1f}%")

viol = [r for r in rows if not r["eq_formula"]]
print(f"\n== нарушения H1: {len(viol)} точек из {len({r['file'] for r in viol})} профилей ==")
print(f"{'diff':>5} распределение: {Counter(r['diff'] for r in viol)}")

print("\n== профили с нарушениями (сводка) ==")
by_prof = defaultdict(list)
for r in viol:
    by_prof[r["file"]].append(r)
for file, rs in sorted(by_prof.items()):
    r0 = rs[0]
    all_pts = per_profile[file]
    ok = sum(x["eq_formula"] for x in all_pts)
    print(f"  {file} n={r0['n']} нарушений {len(rs)}/{len(all_pts)} "
          f"fracs={r0['fracs']} e_min={r0['e_min']} c_max={r0['c_max']}")
    print(f"    prof={r0['prof']}")

# плато: внутри одного профиля все ли intermediate-точки одного размера?
print("\n== плато по профилям ==")
plat = Counter()
for file, rs in per_profile.items():
    szs = {r["size"] for r in rs}
    plat[len(szs)] += 1
print(f"  число различных размеров среди intermediate-точек профиля: {dict(sorted(plat.items()))}")

# зависимость eq_formula от позиции в зоне (нормированной)
print("\n== eq_formula по нормированной позиции в зоне ==")
buckets = defaultdict(list)
for r in rows:
    span = r["d_rip"] - r["d_eq"]
    pos = float((r["D"] - r["d_eq"]) / span) if span > 0 else 0
    buckets[min(int(pos * 4), 3)].append(r["eq_formula"])
for b in sorted(buckets):
    g = buckets[b]
    print(f"  [{b/4:.2f},{(b+1)/4:.2f}): {sum(g)}/{len(g)} = {100*sum(g)/len(g):.0f}%")

# знак diff у нарушений: всегда ли size >= формулы?
print(f"\nзнак diff у нарушений: min={min(r['diff'] for r in viol)}, max={max(r['diff'] for r in viol)}")
neg = [r for r in viol if r["diff"] < 0]
for r in neg[:10]:
    print(f"  diff<0: n={r['n']} D={r['D']} size={r['size']} formula={r['formula']} prof={r['prof']}")
