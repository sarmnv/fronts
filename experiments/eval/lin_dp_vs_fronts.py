"""Lin-DP vs certified budget fronts: semantics agreement and depth scaling.

lin_DP (Lin's DP, AP2-style) is PROVEN-optimal for what it computes --
the BUDGET front s_<= (D) of INTEGER profiles.  So the meaningful
comparison with our certified oracle is not "how optimal" but:

1. Semantics agreement: lin's budget cost vs the certified budget-front
   size at the same D (full sweep over integer db records, N <= 16 --
   larger N make lin's state space explode, which is itself the finding).
   Lin calls are capped (max_calls) and time-boxed (SIGALRM); cap/timeout
   is reported, never silently dropped.

2. Complexity profile: lin call time vs the depth slack D - d_min(a) --
   the parameter its state count grows with.  Micro-bench on uniform
   profiles, N fixed, slack swept.

    ulimit -v 8388608 && .venv/bin/python \
        experiments/eval/lin_dp_vs_fronts.py
"""
from __future__ import annotations

import json
import signal
import time
from fractions import Fraction
from pathlib import Path

from fronts.cellmap.model import F
from fronts.constructors.lin_dp import lin_int_candidate
from fronts.thresholds import d_min as _d_min

ROOT = Path("/home/work/DSE/fronts")
OUT = ROOT / "experiments/eval/out"
MAX_CALLS = 300_000
CALL_BUDGET = 10.0


class _T(Exception):
    pass


def _alarm(sig, frm):
    raise _T()


def lin_timed(a, D):
    t0 = time.monotonic()
    prev = signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, CALL_BUDGET)
    try:
        cand = lin_int_candidate(a, int(D), max_calls=MAX_CALLS)
        status = "ok" if cand is not None else "cap"
    except _T:
        cand, status = None, "timeout"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prev)
    return cand, status, time.monotonic() - t0


def mode_agreement():
    rows = []
    for fn in sorted((ROOT / "db").glob("*/*/*.json")):
        rec = json.loads(fn.read_text())
        a = tuple(F(x) for x in rec["profile"])
        if not all(x.denominator == 1 for x in a) or len(a) > 16:
            continue
        for p in rec["points"]:
            if not p.get("certified") or p.get("size") is None:
                continue
            D = F(p["D"])
            if D.denominator != 1:
                continue
            cand, status, dt = lin_timed(a, D)
            rows.append({"file": str(fn.relative_to(ROOT)),
                         "kind": rec["kind"], "D": str(D),
                         "size": p["size"],
                         "lin": None if cand is None else cand[0],
                         "slack": str(D - _d_min(a)),
                         "status": status, "sec": round(dt, 3)})
    (OUT / "lin_dp_agreement.json").write_text(json.dumps(rows, indent=1))
    ok = [r for r in rows if r["status"] == "ok"]
    agree = sum(1 for r in ok if r["lin"] == r["size"])
    worse = [r for r in ok if r["lin"] > r["size"]]
    budget_ok = [r for r in ok if r["kind"] == "budget"]
    budget_agree = sum(1 for r in budget_ok if r["lin"] == r["size"])
    print(f"calls={len(rows)} ok={len(ok)} "
          f"timeout/cap={len(rows)-len(ok)}")
    print(f"lin == certified size: {agree}/{len(ok)}; "
          f"budget records: {budget_agree}/{len(budget_ok)}")
    print(f"lin WORSE than certified: {len(worse)} {worse[:3]}")
    # exact records: lin budget must be <= exact size
    exact_ok = [r for r in ok if r["kind"] == "exact"]
    viol = [r for r in exact_ok if r["lin"] > r["size"]]
    print(f"exact records: lin<=s_= holds for {len(exact_ok)-len(viol)}/"
          f"{len(exact_ok)}; violations {viol[:3]}")
    return rows


def mode_scaling():
    """Head-to-head: Lin-DP vs the certified budget oracle on the same
    (n, slack) grid.  Both compute s_<= (D) exactly; the comparison is
    the complexity profile, not optimality."""
    from fronts.charge_lp.exact_front import certified_budget_point
    rows = []
    for n in (16, 20, 24):
        a = tuple(Fraction(0) for _ in range(n))
        base = _d_min(a)
        for slack in range(0, 13, 2):
            D = base + slack
            cand, status, dt = lin_timed(a, D)
            lin_cost = None if cand is None else cand[0]
            t0 = time.monotonic()
            try:
                rec = certified_budget_point(a, D, timeout_s=60.0)
                ora_cost, ora_status = rec["cost"], rec["status"]
            except MemoryError:
                ora_cost, ora_status = None, "memerror"
            ora_dt = time.monotonic() - t0
            rows.append({"n": n, "slack": slack,
                         "lin_status": status, "lin_sec": round(dt, 3),
                         "lin": lin_cost,
                         "oracle_sec": round(ora_dt, 2),
                         "oracle": ora_cost, "oracle_status": ora_status})
            print(f"  n={n} slack={slack:2d}: lin {status} {dt:7.2f}s "
                  f"(cost {lin_cost}) | oracle {ora_status} "
                  f"{ora_dt:6.2f}s (cost {ora_cost})", flush=True)
            (OUT / "lin_dp_scaling.json").write_text(json.dumps(rows, indent=1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mode_agreement()
    mode_scaling()


if __name__ == "__main__":
    main()
