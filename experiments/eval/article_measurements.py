"""Замеры для статьи (рецензия коллеги по фрагменту квадрантов).

Часть 1. exact x integer N=128 (свежий код; в docs числа со старого).
Часть 2. Сравнение с общим LP-методом на фиксированном наборе:
  general (allow_oracle=True, timeout_s=10) в ПОДПРОЦЕССЕ с жёстким
  лимитом (атомарный LP иначе повисает): время, certified/total.
  N=8/16 все квадранты; N=32 три real-профиля x rational квадранты.
Часть 3. Разбиение по зонам: classify (спектр+граница), цепочка
  свидетелей решётки (equality_zone с/без), остаток = полный фронт
  минус перечисленное (defect+intermediate+хвост).

Run:  ulimit -v 8388608 && .venv/bin/python -u experiments/eval/article_measurements.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from fractions import Fraction as Fr
from pathlib import Path

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")
FIXED = json.loads(
    (Path("/home/work/DSE/fronts/experiments/eval/out")
     / "quadrants_fixed.json").read_text())

INT_NAMES = ["uniform", "head", "bell", "late", "rand"]
REAL_NAMES = ["uniform_h", "single_h", "single_t", "bell_h",
              "rand_h", "first_h", "early_h"]


def profile(quadrant, name, n):
    from fixed_profiles import integer_profiles, rational_profiles
    src = integer_profiles(n) if "integer" in quadrant \
        else rational_profiles(n)
    return src[name]


def run_front_subprocess(quadrant, name, n, hard_s):
    """Один general-фронт в подпроцессе с жёстким лимитом."""
    code = (
        "import sys, time\n"
        "sys.path.insert(0, '/home/work/DSE/fronts/src')\n"
        "sys.path.insert(0, '/home/work/DSE/fronts/experiments/eval')\n"
        "from fractions import Fraction as Fr\n"
        "from fixed_profiles import integer_profiles, rational_profiles\n"
        "from fronts.build import build_exact_front\n"
        "q, nm, n = sys.argv[1], sys.argv[2], int(sys.argv[3])\n"
        "src = integer_profiles(n) if 'integer' in q else "
        "rational_profiles(n)\n"
        "a = src[nm]\n"
        "t0 = time.time()\n"
        "fr = build_exact_front(a, allow_oracle=True, timeout_s=10,\n"
        "                       with_witnesses=False)\n"
        "dt = time.time() - t0\n"
        "tot = len(fr.points)\n"
        "done = sum(1 for p in fr.points if p.certified)\n"
        "print(f'{dt:.1f} {done} {tot}')\n"
    )
    try:
        p = subprocess.run(
            [sys.executable, "-c", code, quadrant, name, str(n)],
            capture_output=True, text=True, timeout=hard_s)
        if p.returncode != 0 or not p.stdout.strip():
            return None
        dt, done, tot = p.stdout.strip().split()[-3:]
        return float(dt), int(done), int(tot)
    except subprocess.TimeoutExpired:
        return "timeout"
    except Exception:
        return None


def part1_int128():
    print("== Часть 1: exact x integer N=128", flush=True)
    import random
    rng = random.Random(7)
    profs = {
        "uniform": (0,) * 128,
        "bell": tuple(min(i, 127 - i, 4) for i in range(128)),
        "rand_dense": tuple(rng.choice([0, 1, 2, 3]) for _ in range(128)),
    }
    from fronts.build import build_exact_front
    for name, a in profs.items():
        t1 = time.time()
        fr = build_exact_front(a, timeout_s=1800)
        d = time.time() - t1
        open_pts = sum(1 for p in fr.points if not p.certified)
        print(f"exact×int N=128 {name}: {d:.1f}s "
              f"points={len(fr.points)} open={open_pts}", flush=True)


def part2_lp_compare():
    print("== Часть 2: general LP-метод vs specialized", flush=True)
    by = {}
    for r in FIXED:
        if r["wall_s"] is not None:
            by[(r["quadrant"], r["profile"], r["n"])] = r["wall_s"]
    plan = []
    for n in (8, 16):
        for q in ("бюджет×integer", "точный×integer",
                  "бюджет×rational", "точный×rational"):
            for nm in (INT_NAMES if "integer" in q else REAL_NAMES):
                plan.append((q, nm, n, 240))
    for q in ("бюджет×rational", "точный×rational"):
        for nm in ("single_h", "uniform_h", "bell_h"):
            plan.append((q, nm, 32, 600))
    for q, nm, n, hard in plan:
        res = run_front_subprocess(q, nm, n, hard)
        spec = by.get((q, nm, n))
        sp = f"specialized {spec:.2f}s" if spec is not None else "n/a"
        if res == "timeout":
            print(f"general {q} {nm} N={n}: TIMEOUT>{hard}s | {sp}",
                  flush=True)
        elif res is None:
            print(f"general {q} {nm} N={n}: FAILED | {sp}", flush=True)
        else:
            dt, done, tot = res
            print(f"general {q} {nm} N={n}: {dt:.1f}s "
                  f"certified {done}/{tot} | {sp}", flush=True)


def part3_zones():
    print("== Часть 3: разбиение по зонам", flush=True)
    from fronts.build import build_exact_front
    from fronts import thresholds as th2
    from fronts.classify import classify
    import random
    cases = []
    for n in (16, 32, 64):
        rng7 = random.Random(7)
        cases.append(("int", n, "bell",
                      tuple(Fr(min(i, n - 1 - i, 4)) for i in range(n))))
        cases.append(("int", n, "rand_dense",
                      tuple(Fr(rng7.choice([0, 1, 2, 3]))
                             for _ in range(n))))
    cases.append(("real", 16, "single_h",
                  (Fr(0),) * 15 + (Fr(1, 2),)))
    for kind, n, name, a in cases:
        t0 = time.time()
        classify(a)
        t_spec = time.time() - t0
        t0 = time.time()
        th2.equality_zone(a, with_witnesses=False)
        t_bnd = time.time() - t0
        t0 = time.time()
        th2.equality_zone(a, with_witnesses=True)
        t_chain = time.time() - t0
        t0 = time.time()
        fr = build_exact_front(a, timeout_s=600,
                               certify=(kind == "int"),
                               allow_oracle=(kind == "real"))
        t_full = time.time() - t0
        rest = t_full - t_spec - (t_chain - t_bnd)
        print(f"zones {kind} N={n} {name}: spectrum={t_spec:.2f}s "
              f"lattice_chain={t_chain - t_bnd:.2f}s "
              f"rest={rest:.2f}s total={t_full:.2f}s", flush=True)


def main():
    t0 = time.time()
    part1_int128()
    part3_zones()
    part2_lp_compare()
    print(f"\nИТОГ {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
