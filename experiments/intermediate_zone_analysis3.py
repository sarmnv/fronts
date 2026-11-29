"""Третий заход: сопоставление с budget-фронтом и признаки профиля.

Вопросы:
- Совпадает ли s_=(D) с s_<=(D) на intermediate-точках? (budget db)
- От каких признаков профиля зависит нарушение H1 (size > ceil(f-D))?
  признаки: число дробных входов, позиции дробных входов, e_min,
  e_min целый?, span, c_max-(N-1), положение в зоне.
"""
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "db"

# индекс budget-записей по каноническому профилю
budget = {}
for f in (ROOT / "budget").glob("n*/*.json"):
    rec = json.loads(f.read_text())
    if rec["complete"]:
        budget[tuple(rec["profile"])] = rec

rows = []
for f in sorted((ROOT / "exact").glob("n*/*.json")):
    rec = json.loads(f.read_text())
    if not rec["complete"]:
        continue
    a = [Fraction(x) for x in rec["profile"]]
    n = len(a)
    th = {k: Fraction(v) for k, v in rec["thresholds"].items()}
    f_val, d_eq, d_rip = th["f"], th["d_eq"], th["d_ripple"]
    brec = budget.get(tuple(rec["profile"]))
    bpts = {}
    if brec:
        bpts = {Fraction(p["D"]): p["size"] for p in brec["points"]}
    frac_pos = [i for i, x in enumerate(a) if x.denominator != 1]
    feats = dict(
        n=n,
        n_frac=len(frac_pos),
        frac_last=(n - 1 in frac_pos),
        frac_first=(0 in frac_pos),
        e_min=th["f"] - (2 * n - 2),
        e_min_int=((th["f"] - (2 * n - 2)).denominator == 1),
        span=max(a) - min(a),
        c_gap=th["c_max"] - (n - 1),
        has_budget=brec is not None,
    )
    for p in rec["points"]:
        D, size = Fraction(p["D"]), p["size"]
        if not (d_eq < D <= d_rip) or (D - d_eq).denominator == 1:
            continue
        formula = math.ceil(f_val - D)
        b = bpts.get(D)
        # ближайшая бюджетная точка слева от D (бюджет ступенчатый)
        ble = max((d for d in bpts if d <= D), default=None)
        rows.append(dict(file=f.name, prof=rec["profile"], D=D, size=size,
                         formula=formula, viol=(size > formula),
                         diff=size - formula,
                         budget=b, budget_le=(bpts[ble] if ble is not None else None),
                         zone_pos=float((D - d_eq) / (d_rip - d_eq)) if d_rip > d_eq else 0,
                         **feats))

print(f"точек: {len(rows)}")
print(f"\n== s_= vs s_<= (бюджетная ступенька слева) на intermediate-точках ==")
sub = [r for r in rows if r["budget_le"] is not None]
print(f"с budget-записью: {len(sub)}")
eq = sum(r["size"] == r["budget_le"] for r in sub)
print(f"  size_== s_<=: {eq}/{len(sub)} = {100*eq/max(len(sub),1):.1f}%")
gt = [r for r in sub if r["size"] > r["budget_le"]]
print(f"  size_=> s_<=: {len(gt)}; совпадает ли это с нарушениями H1:")
tp = sum(r["viol"] for r in gt)
print(f"    из них viol(H1): {tp}/{len(gt)}")
viol_not_gt = [r for r in sub if r["viol"] and r["size"] <= r["budget_le"]]
print(f"    viol(H1) но size<=budget: {len(viol_not_gt)}")
fp = [r for r in sub if not r["viol"] and r["size"] != r["budget_le"]]
print(f"    не viol, но size != budget: {len(fp)}")

print("\n== нарушения H1 по признакам ==")
def br(key, fn=None):
    if fn is None:
        fn = lambda r: r[key]
    g = defaultdict(list)
    for r in rows:
        g[fn(r)].append(r["viol"])
    for k in sorted(g):
        v = g[k]
        print(f"  {key}={k}: {sum(v)}/{len(v)} = {100*sum(v)/len(v):.0f}%")

br("n_frac")
br("frac_last")
br("e_min_int")
br("e_min", lambda r: str(r["e_min"]))
br("c_gap")

print("\n== нарушения H1: нормированная позиция в зоне (кварты) ==")
g = defaultdict(list)
for r in rows:
    g[min(int(r["zone_pos"] * 4), 3)].append(r["viol"])
for k in sorted(g):
    v = g[k]
    print(f"  Q{k+1}: {sum(v)}/{len(v)} = {100*sum(v)/len(v):.0f}%")

print("\n== пересечение: позиция >= 3/4 И n_frac ==")
for nf in sorted({r["n_frac"] for r in rows}):
    for late in (False, True):
        v = [r["viol"] for r in rows
             if r["n_frac"] == nf and (r["zone_pos"] >= 0.75) == late]
        if v:
            print(f"  n_frac={nf:2d} late_zone={late}: {sum(v)}/{len(v)} = {100*sum(v)/len(v):.0f}%")
