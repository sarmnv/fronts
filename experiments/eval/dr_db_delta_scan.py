"""Проверка ремонтной границы (DB_Delta):  s_{{v}}^=(H) <= q_{{v}} + Delta
на всём корпусе dr_search (те же драйверы A/B/C, N=7).

Мотивация: dr_certificates.json опроверг (DB) со слабиной (Delta-1)_+
(24 профиля, везде s^= = q + Delta); растущая серия насыщает Delta-1.
Здесь граница со слабиной Delta проверяется на каждой singleton-задаче
с минимизаторами; отдельно собираются насыщения s^= - q == Delta и
== Delta-1.

s_{{v}}^=(H) вычисляется по теореме 20 (TB): min cost сетей с
D(M,b) <= H и D(M,b+) == H+1; для фиксированного v один проход по
сетям с группировкой по d+ (для каждого H = d+ - 1 нужен min cost
среди d <= H).

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_db_delta_scan.py
"""
from __future__ import annotations

import json
import sys
import time
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import dr_core as dr
from dr_search import h_window, perturb, N, OUT

JSONL = OUT / "dr_db_delta.jsonl"
REPORT = OUT / "dr_db_delta_report.md"


def s_tagged_all_H(o: dr.ProfileOracle, v: int):
    """{H: s_{{v}}^=(H)} одним проходом по сетям."""
    bplus = tuple(x + (1 if i == v else 0) for i, x in enumerate(o.b))
    key = bplus
    if key not in o.bplus_cache:
        o.bplus_cache[key] = [max(dr.eval_int(rows, bplus)[1])
                              for _, rows, _, _ in o.wd.nets]
    dplus = o.bplus_cache[key]
    delays = o.net_delays()
    best: dict[int, int] = {}
    for (cost, _, _, _), d, dp in zip(o.wd.nets, delays, dplus):
        H = dp - 1
        if d <= H and (H not in best or cost < best[H]):
            best[H] = cost
    return best


def main():
    t0 = time.time()
    fh = open(JSONL, "w")
    stats = {"profiles": 0, "tasks": 0, "violations": 0,
             "sat_delta": 0, "sat_delta_minus1": 0, "below": 0}
    viol = []

    def scan_profile(b, Hs, source):
        b = tuple(b)
        o = dr.ProfileOracle(b)
        stats["profiles"] += 1
        s_tag = {v: s_tagged_all_H(o, v) for v in range(len(b))}
        for H in sorted(Hs):
            C = dr.arrival_snir_C(b, H)
            if C < len(b) - 1:
                continue
            Delta = o.Delta(H)
            if Delta is None:
                continue
            for v in range(len(b)):
                mins, q = o.minimizers(H, v)
                if not mins:
                    continue
                st = s_tag[v].get(H)
                stats["tasks"] += 1
                if st is None:
                    continue
                margin = q + Delta - st
                if margin < 0:
                    stats["violations"] += 1
                    viol.append({"source": source, "b": list(b), "H": H,
                                 "v": v, "C": C, "Delta": Delta, "q": q,
                                 "s_tagged": st})
                    print(f"!!! (DB_Delta) НАРУШЕНА: b={b} H={H} v={v} "
                          f"Delta={Delta} q={q} s^=={st}", flush=True)
                elif st - q == Delta:
                    stats["sat_delta"] += 1
                elif st - q == Delta - 1:
                    stats["sat_delta_minus1"] += 1
                else:
                    stats["below"] += 1
                fh.write(json.dumps({
                    "source": source, "b": list(b), "H": H, "v": v,
                    "Delta": Delta, "q": q, "s_tagged": st,
                    "s_minus_q": st - q}) + "\n")
        fh.flush()

    # драйвер A: полный скан
    tA = time.time()
    for b in product((0, 1, 2), repeat=N):
        Hs = h_window(b)
        if Hs:
            scan_profile(b, Hs, "full_scan_012")
    print(f"A: {time.time()-tA:.0f}s", flush=True)

    # драйвер B: возмущения сидов
    tB = time.time()
    seeds = []
    for h in range(1, 11):
        seeds.append(((0, h, h) + (0,) * (N - 3), h + 2))
    seeds.append(((1, 1, 1, 1, 3, 6), 9))
    seeds.append(((0, 2, 2, 0, 0, 0), 4))
    seeds.append(((0, 1, 8, 4, 7, 1, 7, 5), 12))
    for b, H0 in seeds:
        scan_profile(b, h_window(b), "seed")
        for bb in perturb(b):
            Hs = [H for H in (H0 - 1, H0, H0 + 1)
                  if dr.arrival_snir_C(bb, H) >= N - 1]
            if Hs:
                scan_profile(bb, Hs, "perturb")
    print(f"B: {time.time()-tB:.0f}s", flush=True)

    # драйвер C: семейства
    tC = time.time()
    for h in range(1, 9):
        scan_profile((0, h, h, h) + (0,) * (N - 4), h_window(
            (0, h, h, h) + (0,) * (N - 4)), "triple")
        for extra in (1, 2):
            bb = (0, h, h) + (0,) * (N - 4) + (extra,)
            scan_profile(bb, h_window(bb), "series_tail")
        bb = (0, h, h + 1) + (0,) * (N - 3)
        scan_profile(bb, h_window(bb), "series_skew")
    # сама опровергающая семья (0,h,h-1,0,...)
    for h in range(1, 9):
        bb = (0, h, h - 1) + (0,) * (N - 3)
        scan_profile(bb, h_window(bb), "skew_family")
    print(f"C: {time.time()-tC:.0f}s", flush=True)

    fh.close()
    lines = [
        "# Проверка (DB_Delta): s^=_{{v}}(H) <= q_{{v}} + Delta, N=7",
        "",
        f"- профилей: {stats['profiles']}",
        f"- singleton-задач с минимизаторами и конечным s^=: "
        f"{stats['tasks']}",
        f"- нарушений: {stats['violations']}",
        f"- насыщений s^=-q == Delta: {stats['sat_delta']}",
        f"- насыщений s^=-q == Delta-1: {stats['sat_delta_minus1']}",
        f"- строго ниже (s^=-q < Delta-1): {stats['below']}",
        f"- время: {time.time()-t0:.0f}s",
    ]
    if viol:
        lines.append("\n## Нарушения\n")
        for x in viol:
            lines.append(f"- b={x['b']} H={x['H']} v={x['v']} "
                         f"Delta={x['Delta']} q={x['q']} s^=={x['s_tagged']}")
    REPORT.write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
