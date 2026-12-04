"""Поиск контрпримеров к (MinRep)/(MinS-Rep)/(DR) — задание теоретика
2026-12 (приоритет 1), N <= 7, без перебора N=8.

Драйверы (вместо равномерного случайного перебора):
  A. Полный зональный скан N=7, b_v in {0,1,2}, все H с C >= N-1, все v.
     (У теоретика на N=7 была только выборка: 85 lower-endpoint
     профилей, 252 singleton-задачи, 743 минимизатора.)
  B. Возмущения известных незональных сидов: +-1 в одной или двух
     координатах, H в окне {H-1, H, H+1}.  Сиды:
       - растущая серия (0,h,h,0,...,0), h=1..10 (N=5,6,7), H=h+2;
       - b=(1,1,1,1,3,6), H=9 (6.50, Delta=4);
       - b=(0,2,2,0,0,0), H=4 (AUG-2, k_min=3);
       - b=(0,1,8,4,7,1,7,5), H=12 (6.34/6.48).
  C. Параметрические семейства типа растущей серии: (0,h,h,h,0,..,0)
     (три поздних прихода) и серия с зонирующей добавкой.

Для каждой singleton-задачи проверяются:
  Delta = s_b^=(H) - C;
  зона (Delta=0): (MinRep) — есть минимизатор с gamma<=K;
                  (MinS-Rep) — то же среди минимизаторов с min S_T;
  любой Delta:    (DR) — есть минимизатор с gamma <= K + (Delta-1)_+.

Любое нарушение -> полный сертификат JSON (b,H,chi,C,Delta,q, список
минимизаторов с B,K,S,gamma, repairs).  Агрегаты и содержательные
записи -> dr_search.jsonl; сводка -> dr_search_report.md.

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_search.py
"""
from __future__ import annotations

import json
import sys
import time
from itertools import combinations, product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import dr_core as dr

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")
JSONL = OUT / "dr_search.jsonl"
CERTS = OUT / "dr_certificates.json"
REPORT = OUT / "dr_search_report.md"

N = 7


def minimizer_record(m: dr.Minimizer):
    return {
        "tree": m.tree,
        "depths": list(m.depths),
        "rows": [hex(r) for r in m.rows],
        "outputs": list(m.outputs),
        "B": m.B, "K": m.K, "S": m.S, "gamma": m.gamma,
        "repairs": [[list(x) for x in rep] for rep in m.repairs[:4]],
        "n_repairs": len(m.repairs),
    }


class Scanner:
    def __init__(self):
        self.fh = open(JSONL, "w")
        self.certs = []
        self.stats = {
            "profiles": 0, "tasks": 0, "with_minimizers": 0,
            "minimizers": 0, "zone_tasks": 0,
            "gamma_lt_K": 0, "gamma_eq_K": 0, "gamma_gt_K": 0,
            "K_ge2_repaired": 0,
            "violations": 0,
        }
        self.seen = set()

    def scan_profile(self, b, Hs, source):
        b = tuple(b)
        key = (b, tuple(sorted(Hs)))
        if key in self.seen:
            return
        self.seen.add(key)
        o = dr.ProfileOracle(b)
        self.stats["profiles"] += 1
        for H in sorted(Hs):
            C = dr.arrival_snir_C(b, H)
            if C < len(b) - 1:
                continue
            Delta = o.Delta(H)
            for v in range(len(b)):
                res = o.check(H, v)
                self.stats["tasks"] += 1
                if not res.minimizers:
                    continue
                self.stats["with_minimizers"] += 1
                self.stats["minimizers"] += len(res.minimizers)
                if Delta == 0:
                    self.stats["zone_tasks"] += 1
                for m in res.minimizers:
                    if m.gamma is None:
                        continue
                    if m.gamma < m.K:
                        self.stats["gamma_lt_K"] += 1
                    elif m.gamma == m.K:
                        self.stats["gamma_eq_K"] += 1
                        if m.K >= 2:
                            self.stats["K_ge2_repaired"] += 1
                    else:
                        self.stats["gamma_gt_K"] += 1
                bad = (res.minrep_violation or res.minsrep_violation
                       or res.dr_violation)
                rec = {
                    "source": source, "b": list(b), "H": H, "v": v,
                    "C": C, "Delta": Delta, "q": res.q,
                    "n_min": len(res.minimizers),
                    "min_gamma_minus_K": min(
                        (m.gamma - m.K for m in res.minimizers
                         if m.gamma is not None), default=None),
                    "viol": [name for name, flag in (
                        ("MinRep", res.minrep_violation),
                        ("MinS-Rep", res.minsrep_violation),
                        ("DR", res.dr_violation)) if flag],
                }
                self.fh.write(json.dumps(rec) + "\n")
                if bad:
                    self.stats["violations"] += 1
                    cert = dict(rec)
                    cert["minimizers"] = [minimizer_record(m)
                                          for m in res.minimizers]
                    self.certs.append(cert)
                    print(f"!!! НАРУШЕНИЕ {rec['viol']}: b={b} H={H} v={v} "
                          f"Delta={Delta} q={res.q}", flush=True)
        self.fh.flush()

    def close(self):
        self.fh.close()
        CERTS.write_text(json.dumps(self.certs, indent=1))


def h_window(b, h_lo=None, h_hi=None):
    n = len(b)
    lo = h_lo if h_lo is not None else 1
    hi = h_hi if h_hi is not None else max(b) + n
    return [H for H in range(lo, hi + 1)
            if dr.arrival_snir_C(b, H) >= n - 1]


def driver_full_scan(sc: Scanner):
    t0 = time.time()
    cnt = 0
    for b in product((0, 1, 2), repeat=N):
        Hs = h_window(b)
        if Hs:
            sc.scan_profile(b, Hs, "full_scan_012")
            cnt += 1
    print(f"A. полный скан b in {{0,1,2}}^{N}: {cnt} профилей, "
          f"{time.time()-t0:.0f}s", flush=True)


def perturb(b, radius_two=True):
    """Соседи: +-1 в одной координате; при radius_two — и в двух."""
    n = len(b)
    for v in range(n):
        for d in (-1, 1):
            if b[v] + d < 0:
                continue
            yield b[:v] + (b[v] + d,) + b[v + 1:]
    if not radius_two:
        return
    for v, w in combinations(range(n), 2):
        for dv in (-1, 1):
            for dw in (-1, 1):
                if b[v] + dv < 0 or b[w] + dw < 0:
                    continue
                bb = list(b)
                bb[v] += dv
                bb[w] += dw
                yield tuple(bb)


def driver_perturbations(sc: Scanner):
    t0 = time.time()
    seeds = []
    for h in range(1, 11):
        seeds.append(((0, h, h) + (0,) * (N - 3), h + 2, f"series_h{h}"))
    seeds.append(((1, 1, 1, 1, 3, 6), 9, "ex650"))
    seeds.append(((0, 2, 2, 0, 0, 0), 4, "aug2"))
    seeds.append(((0, 1, 8, 4, 7, 1, 7, 5), 12, "ex634"))
    cnt = 0
    for b, H0, name in seeds:
        sc.scan_profile(b, h_window(b), name)
        for bb in perturb(b):
            Hs = [H for H in (H0 - 1, H0, H0 + 1)
                  if dr.arrival_snir_C(bb, H) >= N - 1]
            if Hs:
                sc.scan_profile(bb, Hs, f"perturb_{name}")
                cnt += 1
    print(f"B. возмущения сидов: {cnt} профилей, "
          f"{time.time()-t0:.0f}s", flush=True)


def driver_families(sc: Scanner):
    t0 = time.time()
    cnt = 0
    for h in range(1, 9):
        # три поздних прихода
        b = (0, h, h, h) + (0,) * (N - 4)
        sc.scan_profile(b, h_window(b), f"triple_h{h}")
        cnt += 1
        # серия с зонирующей добавкой в хвосте
        for extra in (1, 2):
            b = (0, h, h) + (0,) * (N - 4) + (extra,)
            sc.scan_profile(b, h_window(b), f"series_tail{extra}_h{h}")
            cnt += 1
        # серия со сдвинутой парой
        b = (0, h, h + 1) + (0,) * (N - 3)
        sc.scan_profile(b, h_window(b), f"series_skew_h{h}")
        cnt += 1
    print(f"C. параметрические семейства: {cnt} профилей, "
          f"{time.time()-t0:.0f}s", flush=True)


def main():
    t0 = time.time()
    sc = Scanner()
    driver_full_scan(sc)
    driver_perturbations(sc)
    driver_families(sc)
    sc.close()
    st = sc.stats
    lines = [
        "# Поиск контрпримеров к (MinRep)/(MinS-Rep)/(DR), N=7",
        "",
        f"- профилей: {st['profiles']}",
        f"- singleton-задач: {st['tasks']} "
        f"(с минимизаторами: {st['with_minimizers']}, зональных: "
        f"{st['zone_tasks']})",
        f"- минимизаторов: {st['minimizers']}",
        f"- gamma<K / gamma=K / gamma>K: {st['gamma_lt_K']} / "
        f"{st['gamma_eq_K']} / {st['gamma_gt_K']}",
        f"- ремонтов с K>=2 и gamma=K: {st['K_ge2_repaired']}",
        f"- нарушений: {st['violations']}",
        f"- время: {time.time()-t0:.0f}s",
        "",
        "Нарушения (если есть) — в dr_certificates.json; это численная",
        "диагностика, а не доказательство.",
    ]
    REPORT.write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
