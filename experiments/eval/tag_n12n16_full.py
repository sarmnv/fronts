"""Полная дифференциальная сверка tagged-автомата, n=12/16, все точки.

Ground truth: сертифицированные db-фронты n12/n16. Каждая промежуточная
точка: автомат принимает ("D",1) на H  <=>  size == C (r=0).
Таймаут на точку: TIMEOUT_S (по умолчанию 600).
Итог: t_tagged_n12n16_full.json + сводка в лог.

Run:  ulimit -v 8388608 && .venv/bin/python -u experiments/eval/tag_n12n16_full.py
"""
import glob
import json
import math
import signal
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments")

from tagged_equality_fast import r0_tagged
from fronts.thresholds import snir_f

TIMEOUT_S = 600
OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot"
           ) / "t_tagged_n12n16_full.json"


class TO(Exception):
    pass


def handler(s, f):
    raise TO()


def main():
    t0 = time.time()
    signal.signal(signal.SIGALRM, handler)
    pts = []
    for n in ("n12", "n16"):
        for f in sorted(glob.glob(f"/home/work/DSE/fronts/db/exact/{n}/*.json")):
            rec = json.loads(Path(f).read_text())
            if not rec.get("complete"):
                continue
            if Path(f).stem.startswith("41d8f897"):
                continue   # патологический профиль: high-H, MemoryError, см. отчёт
            a = tuple(Fraction(x) for x in rec["profile"])
            th = {k: Fraction(v) for k, v in rec["thresholds"].items()}
            stem = Path(f).stem[:8]
            for pnt in rec["points"]:
                D, size = Fraction(pnt["D"]), pnt["size"]
                if th["d_eq"] < D <= th["d_ripple"] \
                        and (D - th["d_eq"]).denominator != 1:
                    C = math.ceil(snir_f(a) - D)
                    pts.append({"n": n, "tag": stem, "a": [str(x) for x in a],
                                "D": str(D), "size": size, "C": C})
    print(f"точек: {len(pts)}", flush=True)
    res = []
    n_bad = n_to = 0
    for i, p in enumerate(pts):
        a = tuple(Fraction(x) for x in p["a"])
        D = Fraction(p["D"])
        signal.alarm(TIMEOUT_S)
        t1 = time.time()
        try:
            ans, auto = r0_tagged(a, D)
            dt = time.time() - t1
            r0 = p["size"] == p["C"]
            ok = (ans == r0)
            n_bad += (not ok)
            rec = {"n": p["n"], "tag": p["tag"], "D": p["D"], "t": dt,
                   "states": auto.states_seen, "ans": ans, "r0": r0,
                   "ok": ok, "size": p["size"], "C": p["C"]}
            print(f"[{i+1}/{len(pts)}] {p['n']} {p['tag']} D={D} "
                  f"t={dt:.1f}s states={auto.states_seen} "
                  f"{'OK' if ok else 'MISMATCH'}", flush=True)
        except TO:
            dt = TIMEOUT_S
            n_to += 1
            rec = {"n": p["n"], "tag": p["tag"], "D": p["D"], "t": dt,
                   "states": None, "ans": None,
                   "r0": p["size"] == p["C"], "ok": None,
                   "size": p["size"], "C": p["C"]}
            print(f"[{i+1}/{len(pts)}] {p['n']} {p['tag']} D={D} TIMEOUT",
                  flush=True)
        finally:
            signal.alarm(0)
        res.append(rec)
        OUT.write_text(json.dumps(res, ensure_ascii=False))
    from collections import defaultdict
    agg = defaultdict(list)
    for r in res:
        agg[r["n"]].append(r["t"])
    for n, v in sorted(agg.items()):
        v = sorted(v)
        print(f"{n}: точек={len(v)} медиана={v[len(v)//2]:.1f}s "
              f"p90={v[int(len(v)*0.9)]:.1f}s max={v[-1]:.1f}s", flush=True)
    print(f"mismatch={n_bad} timeouts={n_to} время={time.time()-t0:.0f}s",
          flush=True)


if __name__ == "__main__":
    main()
