"""LP против Lin-DP: время полного фронта по 4 квадрантам.

Для каждого профиля и квадранта фронт строится двумя способами:
  lin -- специализированный конвейер (Lin-DP / редукция; без LP-оракула
         в сертифицированных квадрантах; для точного×rational --
         инженерный режим exact-Lin как аналог "Lin отвечает на всё");
  lp  -- общий метод: LP-оракул сертифицирует каждую неформульную точку
         (trust_lin=False; exact -- allow_oracle=True).

Значения свидетельств в обоих режимах должны совпадать (lin-режим
сертифицирован там, где есть теорема; для точного×rational lin -- оценки
и сверяются с LP-оптимумом как regression).

Использование: lp_vs_lin.py [N ...]  (по умолчанию 8).
Результаты: out/lp_vs_lin.json + таблица в stdout.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")
from fronts.build import build_budget_front, build_exact_front
from fixed_profiles import integer_profiles, rational_profiles

OUT = Path("/home/work/DSE/fronts/experiments/eval/out/lp_vs_lin.json")

VARIANTS = {
    "бюджет×integer": {
        "lin": lambda a: build_budget_front(a, allow_oracle=False),
        "lp":  lambda a: build_budget_front(a, trust_lin=False),
    },
    "точный×integer": {
        "lin": lambda a: build_exact_front(a, allow_oracle=False),
        "lp":  lambda a: build_exact_front(a, trust_lin=False,
                                           allow_oracle=True),
    },
    "бюджет×rational": {
        "lin": lambda a: build_budget_front(a, allow_oracle=False),
        "lp":  lambda a: build_budget_front(a, trust_lin=False),
    },
    "точный×rational": {
        "lin": lambda a: build_exact_front(a, certify=False),
        "lp":  lambda a: build_exact_front(a, allow_oracle=True),
    },
}


def run(quad, name, a):
    row = {"quadrant": quad, "profile": name, "n": len(a)}
    fronts = {}
    for mode, builder in VARIANTS[quad].items():
        t0 = time.monotonic()
        f = builder(a)
        dt = time.monotonic() - t0
        fronts[mode] = f
        row[f"{mode}_s"] = round(dt, 4)
        row[f"{mode}_open"] = sum(1 for p in f.points if not p.certified)
    # сверка значений (None == None тоже ок: обе стороны без ответа)
    lin_f, lp_f = fronts["lin"], fronts["lp"]
    lp_vals = {p.D: p.size for p in lp_f.points}
    mism = [str(p.D) for p in lin_f.points
            if p.size is not None and lp_vals.get(p.D) != p.size]
    row["mismatches"] = mism
    print(f"{quad:18s} {name:10s} N={len(a):3d} "
          f"lin={row['lin_s']:8.3f}s (open {row['lin_open']})  "
          f"lp={row['lp_s']:8.3f}s (open {row['lp_open']})  "
          f"mismatch={len(mism)}", flush=True)
    return row


def main():
    ns = [int(x) for x in sys.argv[1:]] or [8]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(OUT.read_text()) if OUT.exists() else []
    done = {(r["quadrant"], r["profile"], r["n"]) for r in rows}
    for n in ns:
        for quad in VARIANTS:
            profs = integer_profiles(n) if quad.endswith("integer") \
                else rational_profiles(n)
            for name, a in profs.items():
                if (quad, name, n) not in done:
                    rows.append(run(quad, name, a))
                    OUT.write_text(json.dumps(rows, indent=1))
    print("LP_VS_LIN_DONE", flush=True)


if __name__ == "__main__":
    main()
