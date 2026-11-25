#!/usr/bin/env python3
"""Stage-by-stage timing of the exact front for ramp N=24.

Finds where the N=24 gallery run stalled (~1.5 h at 100% CPU): each
pipeline stage is timed separately, per-delay oracle calls included.
"""
from __future__ import annotations

import time
from fractions import Fraction as F

from fronts import thresholds as th
from fronts.build import _closure_upper, _oracle_point, equality_front, tail_front
from fronts.cellmap.model import F as FF
from fronts.charge_lp.exact_front import certified_point
from fronts.classify import classify
from fronts.spectrum.critical_dp import Spectrum

A = [F(i, 2) for i in range(24)]


def tick(msg, t0):
    print(f"[{time.perf_counter() - t0:8.1f}s] {msg}", flush=True)


def main():
    t0 = time.perf_counter()
    p = tuple(FF(x) for x in A)

    zm = classify(p)
    tick(f"classify: delays={len(zm.delays)} residual={len(zm.residual)} "
         f"d_min={zm.d_min} d_eq={zm.d_eq} d_max={zm.d_max}", t0)

    t1 = time.perf_counter()
    spec = Spectrum(p)
    tick(f"Spectrum built ({time.perf_counter() - t1:.1f}s)", t1)

    t1 = time.perf_counter()
    eq = equality_front(p)
    tick(f"equality_front: {len(eq)} pts ({time.perf_counter() - t1:.1f}s)", t1)

    t1 = time.perf_counter()
    tail = tail_front(p)
    tick(f"tail_front: {len(tail)} pts ({time.perf_counter() - t1:.1f}s)", t1)

    covered = {pt.D for pt in eq} | {pt.D for pt in tail}
    todo = [d for d in zm.delays if d not in covered]
    print(f"oracle delays: {len(todo)} -> {[str(d) for d in todo]}",
          flush=True)

    for d in todo:
        t1 = time.perf_counter()
        upper = _closure_upper(spec, d)
        t_up = time.perf_counter() - t1
        t1 = time.perf_counter()
        rec = certified_point(p, d, upper=upper, use_fallback=True,
                              max_denominator=10 ** 6, timeout_s=15.0)
        t_or = time.perf_counter() - t1
        pt = _oracle_point(p, d, rec, exact=True)
        tick(f"D={d}: closure={t_up:6.1f}s oracle={t_or:6.1f}s "
             f"status={rec['status']} size={pt.size} "
             f"[{pt.lower},{pt.upper}]", t1)

    for d in zm.residual:
        t1 = time.perf_counter()
        rec = certified_point(p, d, use_fallback=True,
                              max_denominator=10 ** 6, timeout_s=15.0)
        pt = _oracle_point(p, d, rec, exact=True)
        tick(f"residual D={d}: status={rec['status']} size={pt.size}",
             t1)

    tick("DONE", t0)


if __name__ == "__main__":
    main()
