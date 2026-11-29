"""Анализ результатов intermediate_zone_experiments.py."""
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

RES = json.loads((Path(__file__).resolve().parent / "intermediate_exp_results.json").read_text())

ok = [r for r in RES if "error" not in r]
err = [r for r in RES if "error" in r]
print(f"профилей: {len(RES)}, ok: {len(ok)}, ошибок: {len(err)}")
for r in err:
    print("  ERROR:", r["series"], r["tag"], r["error"])
incomplete = [r for r in ok if not r["complete"]]
print(f"неполных фронтов: {len(incomplete)}")
for r in incomplete:
    print("  incomplete:", r["series"], r["tag"])

print("\n== Серия A: нарушения H1 vs число дробных входов k (n=10) ==")
g = defaultdict(lambda: [0, 0])
prof_stat = defaultdict(lambda: [0, 0])  # профилей с хотя бы одним нарушением
for r in ok:
    if r["series"] != "A":
        continue
    k = r["n_frac"]
    for p in r["intermediate"]:
        g[k][0] += p["viol"]
        g[k][1] += 1
    prof_stat[k][0] += any(p["viol"] for p in r["intermediate"])
    prof_stat[k][1] += 1
for k in sorted(g):
    v, t = g[k]
    pv, pt = prof_stat[k]
    print(f"  k={k}: точек viol {v}/{t}" + (f" = {100*v/t:.0f}%" if t else "") +
          f"; профилей с нарушениями {pv}/{pt}")

print("\n== Серия B: один дробный вход на позиции v ==")
for r in ok:
    if r["series"] != "B":
        continue
    inter = r["intermediate"]
    viol = [p for p in inter if p["viol"]]
    sizes = sorted({p["size"] for p in inter})
    print(f"  {r['tag']:>10}: inter={len(inter)} viol={len(viol)} "
          f"sizes={sizes} complete={r['complete']}")
    if viol and len(inter) <= 12:
        print(f"             детально: {[(p['D'], p['size'], p['formula']) for p in inter]}")

print("\n== Серия C: рампы ==")
for r in ok:
    if r["series"] != "C":
        continue
    inter = r["intermediate"]
    viol = [p for p in inter if p["viol"]]
    print(f"  {r['tag']:>32}: inter={len(inter)} viol={len(viol)} complete={r['complete']}")
    if viol:
        print(f"      нарушения: {[(p['D'], p['size'], p['formula']) for p in viol]}")

# сводная проверка H-нижней-оценки
bad = [(r["series"], r["tag"], p) for r in ok for p in r["intermediate"] if p["size"] < p["formula"]]
print(f"\nнарушений нижней оценки s(D) >= ceil(f-D): {len(bad)}")
for b in bad[:5]:
    print(" ", b)
