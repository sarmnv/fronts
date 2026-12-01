"""Матрица 4 квадрантов на фиксированном наборе профилей (ноут, 2026-11-29).

Для N = 8, 16, 32, 64 и профилей из fixed_profiles.py строит фронты:
  бюджет×integer   build_budget_front(allow_oracle=False)
  точный×integer   build_exact_front()
  бюджет×rational  build_budget_front(certify=False, allow_oracle=False)
                   [engineer: real-Lin оценки, без LP]
  точный×rational  build_exact_front(timeout_s=30)    [LP в дефекте и r>=1;
                                                       r=0 -- tree_r0_witness]

Использование: quadrants_fixed.py [N ...]  (по умолчанию все).
Результаты: experiments/eval/out/quadrants_fixed.json + таблица в stdout.
"""
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")
from fronts.build import build_budget_front, build_exact_front
from fronts.classify import classify
from fixed_profiles import integer_profiles, rational_profiles

OUT = Path(os.environ.get(
    "QUADRANTS_OUT", "/home/work/DSE/fronts/experiments/eval/out"))

# жёсткий wall-clock лимит на один фронт точный×rational (сек);
# LP-solve атомарен и мягкий per-point таймаут внутри него не действует
EXACT_RAT_HARD_LIMIT_S = 420.0

# мягкий per-point лимит (сек) для всех фронтов; LP-solve атомарен
# и может его превысить
PER_POINT_TIMEOUT_S = 60.0

# каждый построенный фронт сразу уходит в db/ (см. db/README.md):
# замеры не должны терять посчитанное, база для этого и существует
DB = Path("/home/work/DSE/fronts/db")
_STORE = None


def _save_front(f) -> None:
    global _STORE
    if _STORE is None:
        from fronts.store import FrontStore
        _STORE = FrontStore(DB)
    try:
        _STORE.put(f)
    except Exception as e:  # запись в базу не должна ронять замер
        print(f"  store.put: {type(e).__name__}: {e}", flush=True)


def _exact_rat_child(a, timeout_s, q):
    import time as _t
    t0 = _t.monotonic()
    f = build_exact_front(a, timeout_s=timeout_s)
    q.put((f, _t.monotonic() - t0))


def build_exact_rat_limited(a):
    """Фронт точный×rational с жёстким лимитом; None при превышении."""
    import multiprocessing as mp
    q = mp.Queue()
    proc = mp.Process(target=_exact_rat_child, args=(a, PER_POINT_TIMEOUT_S, q))
    proc.start()
    proc.join(EXACT_RAT_HARD_LIMIT_S)
    if proc.is_alive():
        proc.terminate()
        proc.join()
        return None, EXACT_RAT_HARD_LIMIT_S
    f, dt = q.get()
    return f, dt


def run(quad, name, a, builder):
    zm = classify(a)
    zones = {z: len(zm.of_zone(z))
             for z in ("deficiency", "equality", "intermediate", "tail")}
    t0 = time.monotonic()
    f = builder(a)
    dt = time.monotonic() - t0
    _save_front(f)
    src = Counter(p.source for p in f.points)
    row = {
        "quadrant": quad, "profile": name, "n": len(a),
        "zones": zones, "wall_s": round(dt, 2),
        "points": len(f.points), "complete": f.complete,
        "open": sum(1 for p in f.points if not p.certified),
        "provenance": dict(src),
    }
    print(f"{quad:18s} {name:10s} N={len(a):3d} zones={tuple(zones.values())} "
          f"{dt:7.2f}s pts={len(f.points)} complete={f.complete} "
          f"open={row['open']} {dict(src)}", flush=True)
    return row


def main():
    args = sys.argv[1:]
    quad_filter = None
    ns = []
    for x in args:
        if x.startswith("quad="):
            quad_filter = x[5:]
        else:
            ns.append(int(x))
    ns = ns or [8, 16, 32, 64]
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "quadrants_fixed.json"
    rows = json.loads(out_path.read_text()) if out_path.exists() else []
    done = {(r["quadrant"], r["profile"], r["n"]) for r in rows}
    for n in ns:
        for name, a in integer_profiles(n).items():
            for quad, builder in (
                ("бюджет×integer",
                 lambda a: build_budget_front(a, allow_oracle=False,
                                              timeout_s=PER_POINT_TIMEOUT_S)),
                ("точный×integer",
                 lambda a: build_exact_front(a,
                                             timeout_s=PER_POINT_TIMEOUT_S)),
            ):
                if quad_filter and quad != quad_filter:
                    continue
                if (quad, name, n) not in done:
                    rows.append(run(quad, name, a, builder))
                    out_path.write_text(json.dumps(rows, indent=1))
        for name, a in rational_profiles(n).items():
            if not quad_filter or quad_filter == "бюджет×rational":
                key = ("бюджет×rational", name, n)
                if key not in done:
                    rows.append(run("бюджет×rational", name, a,
                                    lambda a: build_budget_front(
                                        a, certify=True, allow_oracle=False,
                                        timeout_s=PER_POINT_TIMEOUT_S)))
                    out_path.write_text(json.dumps(rows, indent=1))
            if not quad_filter or quad_filter == "точный×rational":
                key = ("точный×rational", name, n)
                if key not in done:
                    f, dt = build_exact_rat_limited(a)
                    if f is None:
                        row = {"quadrant": "точный×rational", "profile": name,
                               "n": n, "zones": None,
                               "wall_s": None, "points": None,
                               "complete": False, "open": None,
                               "provenance": {},
                               "note": f"LP-bound: front exceeds hard limit "
                                       f"{EXACT_RAT_HARD_LIMIT_S:.0f}s "
                                       f"(atomic LP solve)"}
                        rows.append(row)
                        print(f"{'точный×rational':18s} {name:10s} N={n:3d} "
                              f"LP-bound (>{EXACT_RAT_HARD_LIMIT_S:.0f}s)",
                              flush=True)
                    else:
                        rows.append(run("точный×rational", name, a,
                                        lambda a, _f=f: _f))
                        rows[-1]["wall_s"] = round(dt, 2)
                    out_path.write_text(json.dumps(rows, indent=1))
    print("QUADRANTS_FIXED_DONE", flush=True)


if __name__ == "__main__":
    main()
