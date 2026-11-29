"""Разбор серий G/H + проверка гипотез-предикторов.

1. G: сетки нарушений для n=8,12; правило min-позиции: размеры пары ==
   размеры сингла на min(u,v)?
2. Форма последовательности размеров сингла v: зависит ли от n-v?
3. H: константность плато и кандидаты формулы уровня.
4. Существование промежуточных точек vs frac(d_eq) и дробные части профиля.
"""
import json
from fractions import Fraction
from pathlib import Path

RES = json.loads((Path(__file__).resolve().parent /
                  "intermediate_exp_results_ghi.json").read_text())
ok = [r for r in RES if "error" not in r]
print(f"записей: {len(RES)}, ok: {len(ok)}, "
      f"incomplete: {sum(1 for r in ok if not r['complete'])}")

G = {}
for r in ok:
    if r["series"] != "G":
        continue
    parts = {}
    for p in r["tag"].split(","):
        if "=" in p:
            k, v = p.split("=", 1)
            parts[k] = v
        else:
            parts[p] = True
    n = int(parts["n"])
    if "single" in r["tag"]:
        G[(n, "s", int(parts["v"]))] = r
    else:
        G[(n, "p", int(parts["u"]), int(parts["v"]))] = r

for n in (8, 12):
    print(f"\n== G n={n}: синглы — размеры промежуточных точек ==")
    for v in range(n):
        r = G.get((n, "s", v))
        if not r:
            continue
        inter = r["intermediate"]
        sizes = [p["size"] for p in inter]
        frm = [p["formula"] for p in inter]
        print(f"  v={v:2d}: sizes={sizes}")
        print(f"        form ={frm}")

    print(f"\n== G n={n}: сетка нарушений пар ==")
    hdr = "u\\v " + " ".join(f"{v:>4}" for v in range(1, n))
    print(hdr)
    for u in range(n - 1):
        row = []
        for v in range(1, n):
            r = G.get((n, "p", u, v))
            if r is None:
                row.append("    ")
            else:
                row.append(f"{sum(p['viol'] for p in r['intermediate'])}/{len(r['intermediate'])}".rjust(4))
        print(f"{u:>3} " + " ".join(row))

    print(f"\n== G n={n}: проверка min-правила (sizes пары == sizes сингла min) ==")
    match = mism = 0
    for key, r in G.items():
        if key[0] != n or key[1] != "p":
            continue
        _, _, u, v = key
        rs = G.get((n, "s", u))
        if not rs:
            continue
        sp = [p["size"] for p in r["intermediate"]]
        ss = [p["size"] for p in rs["intermediate"]]
        if sp == ss:
            match += 1
        else:
            mism += 1
            if mism <= 10:
                print(f"  mismatch (u={u},v={v}): pair={sp} single={ss}")
    print(f"  совпало {match}, не совпало {mism}")

print("\n== H: плато — константность и уровень ==")
print(f"{'tag':>16} {'e_min':>6} {'c_max':>5} {'f':>4} {'d_eq':>5} {'2N-4':>4} "
      f"{'inter':>5} {'const':>5} {'plateau':>7}")
H_rows = []
for r in ok:
    if r["series"] != "H":
        continue
    a = [Fraction(x) for x in r["profile"]]
    e_min = Fraction(r["f"]) - (2 * r["n"] - 2)
    inter = r["intermediate"]
    sizes = [p["size"] for p in inter]
    const = len(set(sizes)) <= 1
    plat = sizes[0] if sizes and const else None
    H_rows.append(dict(tag=r["tag"], e_min=e_min, c_max=r["c_max"], f=Fraction(r["f"]),
                       d_eq=Fraction(r["d_eq"]), plateau=plat, sizes=sizes,
                       profile=r["profile"]))
    print(f"{r['tag']:>16} {str(e_min):>6} {r['c_max']:>5} {r['f']:>4} {r['d_eq']:>5} "
          f"{2*r['n']-4:>4} {len(sizes):>5} {str(const):>5} {str(plat):>7}")

print("\nкандидаты для уровня плато (по строкам с const-плато):")
for h in H_rows:
    if h["plateau"] is None:
        continue
    p = h["plateau"]
    print(f"  {h['tag']:>16}: plateau={p}  c_max+2={h['c_max']+2}  "
          f"f-e_min-2={h['f']-h['e_min']-2}  f-d_eq+? c_max={h['c_max']}")

print("\n== существование промежуточных точек ==")
from collections import Counter
ex = Counter()
for r in ok:
    a = [Fraction(x) for x in r["profile"]]
    fr_d_eq = Fraction(r["d_eq"]) % 1
    prof_fracs = tuple(sorted({str(x % 1) for x in a}))
    key = (str(fr_d_eq), prof_fracs, bool(r["intermediate"]))
    ex[key] += 1
for (fd, pf, has), cnt in sorted(ex.items(), key=lambda x: (x[0][0], x[0][1])):
    print(f"  frac(d_eq)={fd:>5} fracs={pf} inter={'да' if has else 'НЕТ'}: {cnt}")
