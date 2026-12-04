"""Независимая проверка леммы 90 и классификации interface-барьера.

Часть A (лемма 90, двусторонняя, все профили): для всех b in {0..3}^n,
n=2..7, множество целых H с zero-defect деревом (B == f-H, E == H)
совпадает с отрезком [D_eq(b), e_min(b)+n-1], где D_eq вычислен
независимо (fronts.thresholds, спектральный метод).  Это сильнее
проверки на cut'ах tight-минимизаторов: здесь ВСЕ профили и ВСЕ H.

Часть B (классификация 533/456): для каждого PENT-минимизатора
корпуса и каждого COMPATIBLE-партнёра по классу: сравнение (ell, K)
и рабочего префикса.  Проверяются утверждения: (i) во всех парах K
сохраняется; (ii) каждый PENT имеет партнёра с тем же ell (suffix
change) либо retreat ell на 1-2; (iii) все cap-only PENT имеют
партнёра с тем же ell и тем же рабочим префиксом.

Часть C (r=0 recognition): для профилей n<=6 и всех целых H в
[e_min, e_min+n-1]: build_witness_k(b, full_chi, H, 0, 0, 0) не None
<=> zero-defect дерево существует; каждый выданный свидетель
перепроверен replay (validity, size == f-H, D == H, E == H).

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_lemma90_check.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from itertools import product
from multiprocessing import Pool
from pathlib import Path

ROOT = Path("/home/work/DSE/fronts")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments/eval"))

import dr_core as dr
import fronts.thresholds as th
from fronts.cellmap.model import check_validity
from dr_locked_shared_scan import trees_of, e_prefix
from dr_prefix_interface import process_minimizer
from r1_witness_dp import build_witness_k

OUT = ROOT / "experiments/eval/intermediate_pilot"


# ------------------------------------------------------- часть A

def scan_zone_interval(b):
    b = tuple(int(x) for x in b)
    n = len(b)
    trees = trees_of(n)
    e = e_prefix(b)
    f = 2 * n - 2 + e[-1]
    S = set()
    for rec in trees:
        o = dr.eval_int(rec.rows, b)[1]
        H = max(o)
        if rec.B == f - H:               # B + D = f => D=E=H (Snir)
            S.add(H)
    deq = th.d_eq(b)
    U = e[-1] + n - 1
    expect = set(range(int(deq), U + 1))
    ok = (S == expect)
    rec = None
    if not ok:
        rec = {"b": list(b), "D_eq": str(deq), "U": U,
               "missing": sorted(expect - S), "extra": sorted(S - expect)}
    return ok, rec


# ------------------------------------------------------- часть B

def scan_class_pairs(b):
    """Для классов с PENT: пары (PENT, COMPATIBLE) и их (ell, K, P)."""
    b = tuple(int(x) for x in b)
    n = len(b)
    trees = trees_of(n)
    outs = [dr.eval_int(rec.rows, b)[1] for rec in trees]
    e = e_prefix(b)
    f = 2 * n - 2 + e[-1]
    h_lo, h_hi = max(b) + 1, f - (n - 1)
    pairs = []
    if h_lo > h_hi:
        return pairs
    pouts_cache: dict[int, list] = {}

    def pouts_of(w):
        if w not in pouts_cache:
            bw = b[:w]
            pouts_cache[w] = [dr.eval_int(prec.rows, bw)[1]
                              for prec in trees_of(w)]
        return pouts_cache[w]

    for H in range(h_lo, h_hi + 1):
        C = f - H
        if not any(rec.B == C and max(o) == H
                   for rec, o in zip(trees, outs)):
            continue
        for v in range(n):
            tagged = [i for i, rec in enumerate(trees)
                      if outs[i][-1] == H and b[v] + rec.depths[v] == H]
            if not tagged:
                continue
            p = {i: trees[i].B + (max(outs[i]) - H) for i in tagged}
            q = min(p.values())
            if q <= C:
                continue
            mins = [i for i in tagged if p[i] == q]
            if not any(max(outs[i]) - H > 0 for i in mins):
                continue
            mrecs = [process_minimizer(trees[i], outs[i], b, H, v, q,
                                       n, e, pouts_of)
                     for i in mins]
            pents = [m for m in mrecs
                     if m["status"] == "PREFIX_EXISTS_NO_INTERFACE"]
            comps = [m for m in mrecs if m["status"] == "COMPATIBLE"]
            for m in pents:
                m_cands = {tuple(c["P_rows"]) for c in m["candidates"]}
                ent = {"b": list(b), "H": H, "v": v, "q_v": q,
                       "ell": m["ell"], "K": m["K_T"],
                       "cap_only": all(c["reason"] != "INVALID"
                                       for c in m["candidates"]),
                       "partners": []}
                for m2 in comps:
                    ent["partners"].append({
                        "ell": m2["ell"], "K": m2["K_T"],
                        "same_P": tuple(m2["P_rows"]) in m_cands})
                pairs.append(ent)
    return pairs


def classify_pairs(all_pairs):
    stats = Counter()
    bad = []
    for ent in all_pairs:
        K = ent["K"]
        if any(p["K"] != K for p in ent["partners"]):
            stats["K_changed"] += 1
            bad.append({**ent, "why": "K_changed"})
        same_ell = [p for p in ent["partners"] if p["ell"] == ent["ell"]]
        if same_ell:
            stats["suffix_change"] += 1
            if any(p["same_P"] for p in same_ell):
                stats["suffix_change_same_P"] += 1
            if ent["cap_only"]:
                stats["cap_only_fixed_prefix"] += int(
                    any(p["same_P"] for p in same_ell))
                stats["cap_only_total"] += 1
            continue
        retreats = [ent["ell"] - p["ell"] for p in ent["partners"]
                    if p["ell"] < ent["ell"]]
        if retreats:
            stats["cut_retreat_%d" % min(retreats)] += 1
            if min(retreats) > 2:
                bad.append({**ent, "why": "retreat>2"})
        else:
            stats["NO_partner_left"] += 1
            bad.append({**ent, "why": "no_left_partner"})
    return stats, bad


# ------------------------------------------------------- часть C

def scan_r0_agreement(b):
    b = tuple(int(x) for x in b)
    n = len(b)
    e = e_prefix(b)
    f = 2 * n - 2 + e[-1]
    trees = trees_of(n)
    exist = set()
    for rec in trees:
        o = dr.eval_int(rec.rows, b)[1]
        H = max(o)
        if rec.B == f - H:
            exist.add(H)
    stats = Counter()
    bad = []
    chi = (1 << n) - 1
    for H in range(e[-1], e[-1] + n):
        w = build_witness_k(b, chi, H, 0, 0, 0)
        has = H in exist
        stats["checks"] += 1
        if (w is not None) != has:
            stats["DISAGREE"] += 1
            bad.append({"b": list(b), "H": H, "dp": w is not None,
                        "enum": has})
            continue
        if w is not None:
            rows = tuple(w["rows"]) if isinstance(w, dict) else tuple(w)
            ok, _ = check_validity(rows, n)
            o = dr.eval_int(rows, b)[1]
            good = (ok and sum(r.bit_count() - 1 for r in rows) == f - H
                    and o[-1] == H and max(o) == H)
            stats["witness_replayed"] += 1
            if not good:
                stats["WITNESS_BAD"] += 1
                bad.append({"b": list(b), "H": H, "why": "replay",
                            "rows": [hex(r) for r in rows]})
    return stats, bad


def main():
    t0 = time.time()
    print("=== A: лемма 90 на всех профилях ===", flush=True)
    mism = []
    tot = 0
    for n in range(2, 8):
        profs = list(product((0, 1, 2, 3), repeat=n))
        with Pool(12) as pool:
            for ok, rec in pool.imap_unordered(scan_zone_interval, profs,
                                               chunksize=16):
                tot += 1
                if not ok:
                    mism.append(rec)
        print(f"  N={n} done, mismatches so far: {len(mism)} "
              f"({time.time() - t0:.0f}s)", flush=True)
    print(f"A: profiles={tot} mismatches={len(mism)}", flush=True)

    print("=== B: классификация 533/456 ===", flush=True)
    all_pairs = []
    for n in range(2, 8):
        profs = list(product((0, 1, 2, 3), repeat=n))
        with Pool(12) as pool:
            for prs in pool.imap_unordered(scan_class_pairs, profs,
                                           chunksize=8):
                all_pairs.extend(prs)
    st_b, bad_b = classify_pairs(all_pairs)
    print(f"B: PENT={len(all_pairs)} {dict(st_b)} bad={len(bad_b)}",
          flush=True)

    print("=== C: r=0 recognition ===", flush=True)
    st_c = Counter()
    bad_c = []
    for n in range(2, 7):
        profs = list(product((0, 1, 2, 3), repeat=n))
        with Pool(12) as pool:
            for st, bd in pool.imap_unordered(scan_r0_agreement, profs,
                                              chunksize=8):
                st_c.update(st)
                bad_c.extend(bd)
        print(f"  N={n}: {dict(st_c)} bad={len(bad_c)} "
              f"({time.time() - t0:.0f}s)", flush=True)

    summary = {"A_profiles": tot, "A_mismatches": mism[:50],
               "A_mismatch_count": len(mism),
               "B_PENT": len(all_pairs), "B_stats": dict(st_b),
               "B_bad": bad_b[:50],
               "C_stats": dict(st_c), "C_bad": bad_c[:50],
               "elapsed_s": round(time.time() - t0, 1)}
    (OUT / "dr_lemma90_check_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summary.items()
                      if not isinstance(v, list) or len(str(v)) < 200},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()