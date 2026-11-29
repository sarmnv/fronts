"""Разбор серий E (пары дробных позиций) и F (неоднородный фон)."""
import json
from pathlib import Path

RES = json.loads((Path(__file__).resolve().parent / "intermediate_exp_results.json").read_text())

print("== Серия E: пары (u,v), фон 0, n=10 ==")
print(f"{'u\\v':>4}", *[f"{v:>5}" for v in range(1, 10)])
grid = {}
details = {}
for r in RES:
    if r.get("series") != "E" or "error" in r:
        continue
    u, v = (int(x.split("=")[1]) for x in r["tag"].split(","))
    inter = r["intermediate"]
    nv = sum(p["viol"] for p in inter)
    grid[(u, v)] = (nv, len(inter))
    details[(u, v)] = [(p["D"], p["size"], p["formula"]) for p in inter]
for u in range(9):
    row = []
    for v in range(1, 10):
        if (u, v) in grid:
            nv, t = grid[(u, v)]
            row.append(f"{nv}/{t}".rjust(5))
        else:
            row.append("     ")
    print(f"{u:>4}", *row)

print("\nдетально для v=9 (последняя позиция дробная):")
for u in range(9):
    if (u, 9) in details:
        print(f"  u={u}: {details[(u, 9)]}")

print("\nдетально для u=0:")
for v in range(1, 10):
    if (0, v) in details:
        print(f"  v={v}: {details[(0, v)]}")

print("\n== Серия F: дробный вход на v=9, неоднородный фон ==")
for r in RES:
    if r.get("series") != "F" or "error" in r:
        continue
    inter = r["intermediate"]
    nv = sum(p["viol"] for p in inter)
    sizes = [p["size"] for p in inter]
    print(f"  {r['tag']:>22}: viol={nv}/{len(inter)} sizes={sizes} complete={r['complete']}")
    print(f"      prof={r['profile']}")
