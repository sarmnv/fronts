"""Задание №8 (ревизия), §12.2: проверяемые сертификаты нижней оценки.

Для каждой oracle-записи (lp_certified + fallback) экспортируется
рациональный charge-сертификат exact_lower_bound(a, D, target=size):
двойственные веса w по интервалам, верифицированное рациональное
значение, критический выход.  Проверка сертификата —
rational_replay.verify_certificate: точная рациональная проверка
feasibility по всем деревьям через полиномиальную сепарацию
(min-charge tree DP), т.е. сертификат компактен (O(N^2) дробей) и
проверяется полиномиально.

Если verified value == size, то вместе с replay-свидетелем это
доказывает s_a^=(D) = size.  Для fallback-точек LP-оценка может быть
строго меньше size — тогда честно фиксируется verified lower < size
(закрытие там было поиском / fixed-k DP).

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_lp_certificates.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

ROOT = Path("/home/work/DSE/fronts")
sys.path.insert(0, str(ROOT / "src"))

OUT = ROOT / "experiments/eval/intermediate_pilot"


def _jsonable(o):
    if isinstance(o, Fraction):
        return str(o)
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    return o


def work(rec):
    from fronts.charge_lp.rational_replay import exact_lower_bound
    a = tuple(Fraction(x) for x in rec["a"])
    D = Fraction(rec["D"])
    rows = tuple(int(h, 16) for h in rec["expected_rows"])
    size = sum(r.bit_count() - 1 for r in rows)
    t0 = time.time()
    try:
        res = exact_lower_bound(a, D, target=size)
    except Exception as ex:
        return {"file": rec["file"], "D": rec["D"], "source": rec["source"],
                "error": str(ex)[:200]}
    out = {"file": rec["file"], "D": rec["D"], "source": rec["source"],
           "size": size, "n_lp": res.get("n_lp"),
           "timed_out": res.get("timed_out", False),
           "wall_s": round(time.time() - t0, 2),
           "verified_charge_q": res.get("verified_charge_q"),
           "ceil_bound": res.get("ceil_bound"),
           "bound_kind": res.get("bound_kind"),
           "closed_early": bool(res.get("closed_early"))}
    val = res.get("value")
    out["verified_lower"] = (None if val in (None, math.inf)
                             else str(Fraction(val)))
    out["closes_point"] = bool(res.get("ceil_bound") is not None
                               and res["ceil_bound"] >= size)
    cert = res.get("certificate")
    if cert is not None:
        out["certificate"] = _jsonable(cert)
        out["certificate"]["semantics"] = (
            "verified feasible charge q: q <= B_=^(y)(D) <= s_a^=(D); "
            "проверка — rational_replay.verify_certificate: точная "
            "рациональная проверка по всем деревьям через полиномиальную "
            "сепарацию (min-charge tree DP)")
    return out


def main():
    inputs = [json.loads(l) for l in open(OUT / "dp_deep_inputs.jsonl")]
    oracle = [r for r in inputs if r["source"] in ("lp_certified",
                                                   "fallback")]
    t0 = time.time()
    res = []
    with Pool(5) as pool:
        for i, out in enumerate(pool.imap_unordered(work, oracle,
                                                    chunksize=4)):
            res.append(out)
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(oracle)} ({time.time() - t0:.0f}s)",
                      flush=True)
    with (OUT / "dp_lp_certificates.jsonl").open("w") as fh:
        for r in sorted(res, key=lambda r: (r["file"], r["D"])):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    closes = sum(1 for r in res if r.get("closes_point"))
    print(f"certificates: {len(res)}; closes_point: {closes}; "
          f"no lower: {sum(1 for r in res if r.get('verified_lower') is None)}")
    print(f"elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
