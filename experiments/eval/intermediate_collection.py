"""Ночная сборка промежуточных точек зоны равенства (rational-профили).

Промежуточные задержки D_eq < D <= D_ripple вне решётки существуют только
у рациональных профилей.  Каждая точка решается сертифицированным
LP-оракулом (budget LP -> exact LP -> рациональный реплей -> полный
перебор) с лимитом времени на точку; верхние свидетели сидятся
closure-сетями битсет-спектра, как в build_exact_front.

Результаты дописываются в JSONL (по записи на точку, flush каждую
запись): профиль, пороги, статус, размер, СЕТЬ-свидетель (hex-строки
строк), скобка [ceil(LP), incumbent], время, полный рекорд оракула.
Повторный запуск пропускает уже записанные (profile, D).

Usage: intermediate_collection.py [TIMEOUT_S] [OUT.jsonl]
"""
import sys, time, json, random, os
from fractions import Fraction as Fr

sys.path.insert(0, "/home/work/DSE/fronts/src")
from fronts.classify import classify
from fronts.charge_lp.exact_front import certified_point
from fronts.cellmap.model import F, evaluate_rows
from fronts.spectrum.bitset_dp import BitsetSpectrum

OUT = sys.argv[2] if len(sys.argv) > 2 else \
    "/home/work/DSE/fronts/experiments/eval/intermediate_points.jsonl"
TIMEOUT = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0


def profiles_for(n, rng):
    yield "unif+½", tuple(Fr(1, 2) for _ in range(n))
    yield "head+½", (Fr(9, 2),) + (Fr(0),) * (n - 1)
    yield "bell+½", tuple(Fr(min(i, n - 1 - i, 4))
                          + (Fr(1, 2) if i % 3 == 0 else 0)
                          for i in range(n))
    yield "rand+½", tuple(Fr(rng.choice([0, 1, 2, 3]))
                          + (Fr(1, 2) if i % 2 else 0)
                          for i in range(n))
    yield "late+½", tuple(Fr(0) for _ in range(3 * n // 4)) \
        + (Fr(7, 2),) * (n - 3 * n // 4)
    # разнообразные знаменатели: числитель 0..20, знаменатель 1..16
    yield "randq", tuple(Fr(rng.randint(0, 20), rng.randint(1, 16))
                         for _ in range(n))
    # широкая зона равенства (bell) + смешанные дроби на каждой позиции
    yield "bellq", tuple(Fr(min(i, n - 1 - i, 4))
                         + Fr(rng.randint(0, 5),
                              rng.choice([3, 4, 7, 9, 16]))
                         for i in range(n))
    # округление "вещественных": равномерные реалы на сетке 1/16
    # со случайными числителями, форма -- двухуровневый профиль
    yield "real16", tuple(Fr(rng.randint(0, 20), 16) if i % 2
                          else Fr(rng.randint(0, 4), 1)
                          for i in range(n))


def _json_safe(v):
    if isinstance(v, Fr):
        return str(v)
    if isinstance(v, dict):
        return {k: _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    return v


def rows_to_hex(rows):
    return [format(int(r), "x") for r in rows] if rows is not None else None


def main():
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as fh:
            for line in fh:
                r = json.loads(line)
                done.add((r["n"], r["kind"], r["D"]))
    fh = open(OUT, "a", buffering=1)

    rng = random.Random(20261127)
    for n in range(24, 5, -1):            # тяжёлые N первыми
        for kind, a in profiles_for(n, rng):
            a = tuple(F(x) for x in a)
            zm = classify(a)
            inter = zm.of_zone("intermediate")
            if not inter:
                continue
            spec = BitsetSpectrum(a)
            base = {"n": n, "kind": kind,
                    "profile": [str(x) for x in a],
                    "d_min": str(zm.d_min), "d_eq": str(zm.d_eq),
                    "c_max": zm.c_max, "f": str(zm.f),
                    "d_ripple": str(zm.d_ripple),
                    "n_intermediate": len(inter), "timeout_s": TIMEOUT}
            for D in inter:
                if (n, kind, str(D)) in done:
                    continue
                upper = None
                try:
                    tree = spec.witness(D)
                    from fronts.spectrum.bitset_dp import \
                        pruning_closure_rows
                    rows = pruning_closure_rows(n, tree)
                    cost, outs, _ = evaluate_rows(list(rows), a)
                    if max(outs) == D:
                        upper = (cost, tuple(rows))
                except Exception:
                    upper = None
                t0 = time.monotonic()
                try:
                    rec = certified_point(a, D, upper=upper,
                                          timeout_s=TIMEOUT)
                except MemoryError:
                    rec = {"status": "memory_error"}
                dt = time.monotonic() - t0
                rec_json = _json_safe({k: v for k, v in rec.items()
                                       if k != "rows"})
                record = {**base, "D": str(D), "t_s": round(dt, 3),
                          "rows_hex": rows_to_hex(rec.get("rows")),
                          "certified": rec.get("status") in (
                              "certified_without_critical",
                              "certified_without_search",
                              "exact_fallback", "budget_fallback"),
                          "oracle": rec_json}
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(f"n={n} {kind} D={D}: {rec.get('status')} "
                      f"{dt:.1f}s", flush=True)
    fh.close()
    print("INTERMEDIATE_COLLECTION_DONE")


if __name__ == "__main__":
    main()
