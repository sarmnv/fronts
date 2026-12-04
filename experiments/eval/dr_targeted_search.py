"""Адресный поиск контрпримера к границе q+Delta (задание 2 теоретика,
2026-12-02).  НЕ широкий скан: возмущаются только профили с опасными
признаками, извлечёнными из существующего корпуса.

Опасные признаки singleton-задачи (b,H,v):
  D1: единственный q-минимизатор;
  D2: max(S_T - K_T) >= 2 (большой excess-слак);
  D3: gamma == S_T у какого-то минимизатора (нет excess collapse);
  D4: Delta in {1,2};
  D5: >= 2 независимых excess-строк (o_x > H) при одном глобальном K_T.
Задача опасна, если (D1 или D3) и D2 и D4 — механизм исходного
контрпримера; D5 учитывается как усилитель.

Проход 1: корпус dr_search (те же драйверы A/B/C + skew-семья),
отбор опасных (b,H).
Проход 2: возмущения опасных профилей (+-1 в 1-2 координатах, H+-1);
для каждой задачи считаются eps_net = s^= - q - Delta и
eps_rep = min(gamma-K) - Delta.  Нарушение любой из границ ->
полный сертификат.

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_targeted_search.py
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

JSONL = OUT / "dr_targeted.jsonl"
CERTS = OUT / "dr_targeted_certificates.json"
REPORT = OUT / "dr_targeted_report.md"


def corpus_profiles():
    seen = set()

    def add(b, Hs):
        b = tuple(b)
        for H in Hs:
            if (b, H) not in seen:
                seen.add((b, H))
                yield b, H

    for b in product((0, 1, 2), repeat=N):
        yield from add(b, h_window(b))
    seeds = [((0, h, h) + (0,) * (N - 3), h + 2) for h in range(1, 11)]
    seeds += [((1, 1, 1, 1, 3, 6), 9), ((0, 2, 2, 0, 0, 0), 4),
              ((0, 1, 8, 4, 7, 1, 7, 5), 12)]
    for b, H0 in seeds:
        yield from add(b, h_window(b))
        for bb in perturb(b):
            yield from add(bb, [H for H in (H0 - 1, H0, H0 + 1)
                                if dr.arrival_snir_C(bb, H) >= N - 1])
    for h in range(1, 9):
        for bb in ((0, h, h, h) + (0,) * (N - 4),
                   (0, h, h) + (0,) * (N - 4) + (1,),
                   (0, h, h) + (0,) * (N - 4) + (2,),
                   (0, h, h + 1) + (0,) * (N - 3),
                   (0, h, h - 1) + (0,) * (N - 3)):
            yield from add(bb, h_window(bb))


def dangerous_tasks(o, H, Delta):
    """Список (v, flags) опасных задач профиля при данном H."""
    out = []
    for v in range(o.n):
        mins, q = o.minimizers(H, v)
        if not mins:
            continue
        flags = set()
        if len(mins) == 1:
            flags.add("D1")
        if any(m.S - m.K >= 2 for m in mins):
            flags.add("D2")
        if any(m.gamma is not None and m.gamma == m.S for m in mins):
            flags.add("D3")
        if Delta in (1, 2):
            flags.add("D4")
        if any(sum(1 for x in m.outputs if x > H) >= 2 for m in mins):
            flags.add("D5")
        if (("D1" in flags) or ("D3" in flags)) and "D2" in flags \
                and "D4" in flags:
            out.append((v, sorted(flags), q, mins))
    return out


def main():
    t0 = time.time()
    # ---- проход 1: опасные профили корпуса ----
    dangerous = {}
    n_tasks = 0
    for b, H in corpus_profiles():
        o = dr.ProfileOracle(b)
        C = dr.arrival_snir_C(b, H)
        if C < N - 1:
            continue
        Delta = o.Delta(H)
        if Delta is None:
            continue
        for v, flags, q, mins in dangerous_tasks(o, H, Delta):
            n_tasks += 1
            dangerous.setdefault((b, H), set()).update(flags)
    print(f"проход 1: {n_tasks} опасных задач, "
          f"{len(dangerous)} опасных профилей, {time.time()-t0:.0f}s",
          flush=True)

    # ---- проход 2: возмущения опасных профилей ----
    fh = open(JSONL, "w")
    certs = []
    stats = {"profiles": 0, "tasks": 0, "eps_net_pos": 0,
             "eps_rep_pos": 0, "sat_net": 0, "sat_rep": 0}
    checked = set()

    def scan(b, Hs, source):
        b = tuple(b)
        o = dr.ProfileOracle(b)
        stats["profiles"] += 1
        for H in sorted(Hs):
            if (b, H) in checked:
                continue
            checked.add((b, H))
            C = dr.arrival_snir_C(b, H)
            if C < N - 1:
                continue
            Delta = o.Delta(H)
            if Delta is None:
                continue
            for v in range(o.n):
                mins, q = o.minimizers(H, v)
                if not mins:
                    continue
                st = o.s_tagged(H, (v,))
                stats["tasks"] += 1
                gk = min((m.gamma - m.K for m in mins
                          if m.gamma is not None), default=None)
                eps_net = None if st is None else st - q - Delta
                eps_rep = None if gk is None else gk - Delta
                if eps_net and eps_net > 0:
                    stats["eps_net_pos"] += 1
                if eps_rep and eps_rep > 0:
                    stats["eps_rep_pos"] += 1
                if eps_net == 0:
                    stats["sat_net"] += 1
                if eps_rep == 0:
                    stats["sat_rep"] += 1
                fh.write(json.dumps({
                    "source": source, "b": list(b), "H": H, "v": v,
                    "Delta": Delta, "q": q, "s_tagged": st,
                    "min_gamma_minus_K": gk,
                    "eps_net": eps_net, "eps_rep": eps_rep}) + "\n")
                if (eps_net or 0) > 0 or (eps_rep or 0) > 0:
                    cert = {
                        "source": source, "b": list(b), "H": H, "v": v,
                        "C": C, "Delta": Delta, "q": q, "s_tagged": st,
                        "eps_net": eps_net, "eps_rep": eps_rep,
                        "minimizers": [
                            {"tree": m.tree, "depths": list(m.depths),
                             "rows": [hex(r) for r in m.rows],
                             "outputs": list(m.outputs),
                             "B": m.B, "K": m.K, "S": m.S,
                             "gamma": m.gamma,
                             "repairs": [[list(x) for x in r]
                                         for r in m.repairs]}
                            for m in mins],
                    }
                    certs.append(cert)
                    print(f"!!! НАРУШЕНИЕ q+Delta: b={b} H={H} v={v} "
                          f"eps_net={eps_net} eps_rep={eps_rep}", flush=True)
        fh.flush()

    t1 = time.time()
    for (b, H0), flags in sorted(dangerous.items()):
        scan(b, [H0], "dangerous")
        for bb in perturb(b):
            Hs = [H for H in (H0 - 1, H0, H0 + 1)
                  if dr.arrival_snir_C(bb, H) >= N - 1]
            if Hs:
                scan(bb, Hs, "dangerous_perturb")
    print(f"проход 2: {time.time()-t1:.0f}s", flush=True)

    fh.close()
    CERTS.write_text(json.dumps(certs, indent=1))
    lines = [
        "# Адресный поиск контрпримера к q+Delta (N=7)",
        "",
        f"- опасных профилей корпуса: {len(dangerous)}",
        f"- проверено профилей (с возмущениями): {stats['profiles']}",
        f"- singleton-задач: {stats['tasks']}",
        f"- нарушений eps_net>0 (s^= > q+Delta): {stats['eps_net_pos']}",
        f"- нарушений eps_rep>0 (gamma-K > Delta у всех): "
        f"{stats['eps_rep_pos']}",
        f"- насыщений eps_net=0: {stats['sat_net']}",
        f"- насыщений eps_rep=0: {stats['sat_rep']}",
        f"- время: {time.time()-t0:.0f}s",
    ]
    REPORT.write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
