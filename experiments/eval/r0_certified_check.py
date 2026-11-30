"""Задание §1: проверка r=0 на сертифицированной базе (374 точки).

Для каждой exact-записи db и каждой СТРОГОЙ промежуточной сертифицированной
точки с size == C (C = f - D_j, D_j = d_eq + floor(D - d_eq)):
  1. окружение: H = floor(D), b_v = ceil(a_v - D) + H, chi = {v : D - a_v ∈ Z};
  2. tagged-автомат: mem(N, ("D",1), H) == True   (TaggedEqualityAutomaton);
  3. свидетель: constructors.witness_dp.r0_witness(a, D) -> rows размера C;
  4. независимый replay: evaluate_rows(rows, a) -> cost == C, max == D;
  5. replay свидетеля на b: max outputs_b == H (согласованность округления).

Любой FAIL сохраняется полным JSON (профиль, D, b, chi, rows, outputs).
MemoryError на точке фиксируется и не останавливает прогон.

Output: experiments/eval/intermediate_pilot/r0_certified_check.jsonl
         + итоговый лог с числами по ширинам.

Run:  ulimit -v 8388608 && .venv/bin/python -u experiments/eval/r0_certified_check.py
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments")

from fronts.cellmap.model import evaluate_rows
from fronts.thresholds import snir_f
from fronts.constructors.witness_dp import r0_witness
from tagged_equality import r0_tagged

DB = Path("/home/work/DSE/fronts/db/exact")
OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")


def formula_points():
    """Все строгие промежуточные точки db с size == C."""
    pts = []
    for f in sorted(DB.glob("n*/*.json")):
        rec = json.loads(f.read_text())
        if not rec.get("complete"):
            continue
        a = tuple(Fraction(x) for x in rec["profile"])
        th = {k: Fraction(v) for k, v in rec["thresholds"].items()}
        d_eq = th["d_eq"]
        fval = snir_f(a)
        for pnt in rec["points"]:
            D = Fraction(pnt["D"])
            size = pnt["size"]
            if not (d_eq < D <= th["d_ripple"]):
                continue
            Dj = d_eq + int(D - d_eq)
            if not (Dj < D < Dj + 1):
                continue
            C = fval - Dj
            if size == C:
                pts.append({"file": f.stem, "n": len(a),
                            "a": [str(x) for x in a], "D": str(D),
                            "size": size, "C": int(C)})
    return pts


def check_point(p):
    a = tuple(Fraction(x) for x in p["a"])
    D = Fraction(p["D"])
    H = D.numerator // D.denominator
    b = tuple(H + (av - D).__ceil__() for av in a)
    chi = frozenset(v for v in range(len(a))
                    if (D - a[v]).denominator == 1)
    rec = {"file": p["file"], "n": p["n"], "D": p["D"], "H": H,
           "C": p["C"], "size": p["size"]}
    # 2. tagged-автомат
    ans, auto = r0_tagged(a, D)
    rec["automaton"] = bool(ans)
    rec["states"] = auto.states_seen
    # 3-4. свидетель + независимый replay
    wit = r0_witness(a, D)
    if wit is None:
        rec["witness"] = None
        rec["ok"] = False
        rec["fail"] = "no_witness"
        return rec
    rows, C = wit
    cost, outputs, _ = evaluate_rows(list(rows), a)
    rec["witness_cost"] = cost
    rec["witness_D"] = str(max(outputs))
    rec["witness_rows_hex"] = [hex(r) for r in rows]
    # 5. replay на b
    _, outb, _ = evaluate_rows(list(rows), b)
    rec["witness_H_b"] = int(max(outb))
    rec["ok"] = (ans and cost == p["C"] and max(outputs) == D
                 and max(outb) == H)
    if not rec["ok"]:
        rec["fail"] = ("automaton_reject" if not ans else
                       "replay_mismatch")
    return rec


def main():
    import subprocess
    import os
    t0 = time.time()
    pts = formula_points()
    by_n = defaultdict(int)
    for p in pts:
        by_n[p["n"]] += 1
    print(f"формульных точек: {len(pts)}; по ширинам: "
          f"{dict(sorted(by_n.items()))}", flush=True)
    out_path = OUT / "r0_certified_check.jsonl"
    done = set()
    if out_path.exists():
        for line in open(out_path):
            try:
                r = json.loads(line)
                done.add((r.get("file"), r.get("D")))
            except json.JSONDecodeError:
                pass
    out = open(out_path, "a")
    stats = defaultdict(lambda: {"ok": 0, "fail": 0, "mem": 0, "to": 0})
    n_fail = 0
    todo = [p for p in pts if (p["file"], p["D"]) not in done]
    print(f"осталось: {len(todo)} (уже сделано {len(done)})", flush=True)
    for i, p in enumerate(todo):
        try:
            proc = subprocess.run(
                [sys.executable, __file__, "--worker"],
                input=json.dumps(p), capture_output=True, text=True,
                timeout=900)
            if proc.returncode != 0 or not proc.stdout.strip():
                rec = {"file": p["file"], "n": p["n"], "D": p["D"],
                       "ok": False,
                       "fail": "MemoryError" if proc.returncode < 0 or
                       "MemoryError" in proc.stderr else
                       ("timeout" if proc.returncode == -9 else
                        f"rc={proc.returncode}")}
                if "MemoryError" in proc.stderr:
                    stats[p["n"]]["mem"] += 1
                elif proc.returncode == -9:
                    stats[p["n"]]["to"] += 1
            else:
                rec = json.loads(proc.stdout.strip().splitlines()[-1])
        except subprocess.TimeoutExpired:
            rec = {"file": p["file"], "n": p["n"], "D": p["D"],
                   "ok": False, "fail": "timeout"}
            stats[p["n"]]["to"] += 1
        stats[p["n"]]["ok" if rec["ok"] else "fail"] += 1
        if not rec["ok"]:
            n_fail += 1
            rec["point"] = p
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.flush()
        if (i + 1) % 25 == 0:
            print(f"[{i+1}/{len(todo)}] {time.time()-t0:.0f}s "
                  f"fails={n_fail}", flush=True)
    out.close()
    print(f"\nИТОГ ({time.time()-t0:.0f}s): fails={n_fail}")
    for n in sorted(stats):
        s = stats[n]
        print(f"  n={n}: ok={s['ok']} fail={s['fail']} "
              f"mem={s['mem']} to={s['to']}", flush=True)


if "--worker" in sys.argv:
    p = json.loads(sys.stdin.read())
    try:
        print(json.dumps(check_point(p), ensure_ascii=False))
    except MemoryError:
        sys.exit(3)
    sys.exit(0)


if __name__ == "__main__":
    main()
