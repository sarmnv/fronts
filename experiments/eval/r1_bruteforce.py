"""Задание §3 (редакция 2026-11-30): brute-force r=1 на малых профилях.

Приняты исправленные теоретиком фильтры после отзыва critical-leaf
sandwich (вторая половина неверна: оценки b_v-v+1<=emin и
d_T(0)<=d_T(v)+v-1 имеют противоположные направления и не складываются).

Конфигурация (b, chi, H), C = f(b) - H:
  s_tag = min { cells(M) : global tagged delay(M) == (H,1) }
  s_tag == C   -> r=0;  s_tag == C+1 -> r=1 (основной пакет);
  s_tag >= C+2 -> r>=2 (счётчик + минимальные примеры slack>=2).

Для каждого случая r=1:
  (L1):  есть ли оптимум (размера C+1) с tagged-последним выходом?
         Нет -> контрпример к (L1) (самостоятельная лемма; полнота
         исправленного (A)/(B) от неё не зависит).
  Плохие оптимизаторы (global=(H,1), last=(H,0)): ТОЛЬКО сырые записи
         (прежние инварианты ядра отозваны; нарушения НЕ являются FAIL).
  Свидетели (исправленные фильтры, регрессионный тест обязан принять):
    (A): B_T=C+1, D_T=H, global tagged канонической сети == (H,1);
         последняя пометка и взвешенные глубины НЕ фильтруются;
    (B): B_T=C, D_T=H, валидная добавляемая ячейка c, сохраняющая T,
         M_T+{c} global tagged == (H,1); E_T не фильтруется, последняя
         пометка любая; плохой кандидат (B) -- законный свидетель.
    ни (A), ни (B) -> FAIL.
  §4:  структурная классификация КАЖДОГО оптимума: либо канонический
         (B_T=C+1, E=(H,1), M==M_T), либо база+одна ячейка с global
         tagged (H,1); иное сочетание -> контрпример классификации.

Регрессионный контрпример: b=(0,0,0,0), chi={2}, H=3 -- DP/поиск обязан
принять канонический свидетель (A) (вклад листа 3 равен 1 < H-1).

Оптимизация: один mask-replay на (b, M); chi -- битовым AND.
Пространства: N=4,5 {0,1,2}; N=6 {0,1,2}; N=6,7 {0,1}.

Output: experiments/eval/intermediate_pilot/r1_bruteforce.jsonl
         + r1_bruteforce_report.md

Run:  ulimit -v 8388608 && .venv/bin/python -u experiments/eval/r1_bruteforce.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path

sys.path.insert(0, "/home/work/DSE/fronts/src")
sys.path.insert(0, "/home/work/DSE/fronts/experiments")

from fronts.cellmap.model import evaluate_rows, valid_row, tree_to_rows
from fronts.cellmap import all_networks
from fronts.thresholds import e_min, equality_zone
from tree_hypothesis import gen_trees
from lift_search import cells_of_tree, leaf_depths
from check_lemma_L import last_tree_cells, cells_of

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")

TREES = {}


def trees(n):
    if n not in TREES:
        TREES[n] = gen_trees(0, n - 1)
    return TREES[n]


# ----------------------------------------------------------------- replay

def tagged_replay_masks(rows, b):
    """Пер-выходные (level, mask критических листьев) без пометки chi."""
    n = len(b)
    levels = []
    for x, row in enumerate(rows):
        srcs = [y for y in range(x + 1) if (row >> y) & 1]
        cur = {x: (b[x], 1 << x)}
        for k in range(len(srcs) - 2, -1, -1):
            y, z = srcs[k], srcs[k + 1]
            lz, mz = cur[z]
            lr, mr = levels[z - 1][y]
            if lz > lr:
                cur[y] = (lz + 1, mz)
            elif lr > lz:
                cur[y] = (lr + 1, mr)
            else:
                cur[y] = (lz + 1, mz | mr)
        levels.append(cur)
    return [(levels[x][0][0], levels[x][0][1]) for x in range(n)]


def tagged_delay(pairs, chi_bits, n):
    gl = (0, 0)
    for lv, mk in pairs:
        tg = 1 if (mk & chi_bits) else 0
        if (lv, tg) > gl:
            gl = (lv, tg)
    lv, mk = pairs[n - 1]
    return gl, (lv, 1 if (mk & chi_bits) else 0)


def canon(cells, n, b):
    per_row = [set() for _ in range(n)]
    for u, v in cells:
        per_row[v].add((u, v))
    return tree_to_rows(n, per_row)


# ------------------------------------------------------- witness families

def family_A(tcells, b, H, C, n, chi_bits):
    """(A): B_T=C+1, D_T=H, global tagged канонической сети (H,1).
    Диагностика (не фильтр): emin+d0, two-level, contrib."""
    rows = canon(set(tcells), n, b)
    cost = sum(r.bit_count() - 1 for r in rows)
    _, outs, _ = evaluate_rows(rows, b)
    if not (cost == C + 1 and outs[n - 1] == H):
        return None
    gl, last = tagged_delay(tagged_replay_masks(rows, b), chi_bits, n)
    if gl != (H, 1):
        return None
    dT = leaf_depths(set(tcells), n)
    contrib = [b[v] + dT[v] for v in range(n)]
    return {"B_T": cost, "d_T0": dT[0], "E_T": int(max(outs)),
            "emin_plus_d0": int(e_min(b) + dT[0]),
            "contrib": contrib,
            "two_level": all(c in (H - 1, H) for c in contrib),
            "global": list(gl), "last": list(last),
            "rows_hex": [hex(r) for r in rows]}


def family_B(tcells, b, H, C, n, chi_bits):
    """(B): B_T=C, D_T=H + валидная сохраняющая дерево ячейка c с
    global tagged (H,1) у M_T+{c}. E_T и плоскость -- диагностика."""
    rows = canon(set(tcells), n, b)
    cost = sum(r.bit_count() - 1 for r in rows)
    _, outs, _ = evaluate_rows(rows, b)
    if not (cost == C and outs[n - 1] == H):
        return None
    dT = leaf_depths(set(tcells), n)
    contrib = [b[v] + dT[v] for v in range(n)]
    flat = all(c == H for c in contrib)
    eT = int(max(outs))
    tc = frozenset(tcells)
    for x in range(1, n):
        for u in range(1, x):
            if (rows[x] >> u) & 1:
                continue
            rows2 = list(rows)
            rows2[x] |= 1 << u
            if not valid_row(rows2, x, rows2[x]):
                continue
            if last_tree_cells(cells_of(rows2), n) != tc:
                continue
            gl, last = tagged_delay(tagged_replay_masks(rows2, b),
                                    chi_bits, n)
            if gl == (H, 1):
                return {"B_T": cost, "E_T": eT, "cell": [u, x],
                        "flat": flat, "contrib": contrib,
                        "global": list(gl), "last": list(last),
                        "rows_hex": [hex(r) for r in rows2]}
    return None


# ------------------------------------------------------ §4 классификация

def classify_optimizer(rows, b, H, C, n, chi_bits):
    """Структурная классификация одного оптимума (задание §4)."""
    cells = cells_of(rows)
    tc = last_tree_cells(cells, n)
    rowsT = canon(set(tc), n, b)
    dT = leaf_depths(set(tc), n)
    bT = sum(r.bit_count() - 1 for r in rowsT)
    _, outsT, _ = evaluate_rows(rowsT, b)
    glT, _ = tagged_delay(tagged_replay_masks(rowsT, b), chi_bits, n)
    canonical = (bT == C + 1 and glT == (H, 1)
                 and cells_of(rowsT) == cells)
    base_one_cell = False
    if bT == C and cells_of(rowsT) < cells:
        extra = cells - cells_of(rowsT)
        if len(extra) == 1:
            (u, x), = extra
            gl, _ = tagged_delay(tagged_replay_masks(rows, b),
                                 chi_bits, n)
            base_one_cell = gl == (H, 1)
    return {"canonical_A": canonical, "base_plus_cell_B": base_one_cell,
            "B_T": bT, "E_T": int(max(outsT))}


# ------------------------------------------------------------------- main

def scan_space(n, values, tag, fh, t0, stats, slack2_examples):
    nets = all_networks(n)
    for b in product(values, repeat=n):
        b = tuple(int(v) for v in b)
        f = int(equality_zone(tuple(Fraction(x) for x in b),
                              with_witnesses=False)["f"])
        h_lo = max(b) + 1
        h_hi = f - (n - 1)
        if h_lo > h_hi:
            continue
        per_net = []
        for rows in nets:
            cost = sum(r.bit_count() - 1 for r in rows)
            per_net.append((cost, rows, tagged_replay_masks(rows, b)))
        for H in range(h_lo, h_hi + 1):
            C = f - H
            for chi_bits in range(1 << n):
                s_tag = None
                opt = []
                for cost, rows, pairs in per_net:
                    gl, last = tagged_delay(pairs, chi_bits, n)
                    if gl == (H, 1):
                        if s_tag is None or cost < s_tag:
                            s_tag = cost
                            opt = [(rows, last)]
                        elif cost == s_tag:
                            opt.append((rows, last))
                if s_tag is None:
                    continue
                if s_tag == C:
                    stats["r0"] += 1
                    continue
                if s_tag > C + 1:
                    stats["r_ge2"] += 1
                    # минимальные примеры с slack >= 2 (задание §3.3)
                    rows0, _ = opt[0]
                    cells = cells_of(rows0)
                    tc = last_tree_cells(cells, n)
                    dT = leaf_depths(set(tc), n)
                    _, outsT, _ = evaluate_rows(canon(set(tc), n, b), b)
                    gap = H - outsT[n - 1]
                    r = s_tag - C
                    slack = r - gap
                    if slack >= 2 and len(slack2_examples) < 50:
                        slack2_examples.append({
                            "space": tag, "n": n, "b": list(b), "H": H,
                            "C": C, "r": r, "gap": gap, "slack": slack,
                            "chi": [int((chi_bits >> v) & 1)
                                    for v in range(n)],
                            "rows_hex": [hex(rw) for rw in rows0]})
                    continue
                # ---- случай r=1 ----
                stats["r1"] += 1
                good = sum(1 for _, last in opt if last == (H, 1))
                bad = [(rows, last) for rows, last in opt
                       if last == (H, 0)]
                rec = {
                    "space": tag, "n": n, "b": list(b), "H": H, "C": C,
                    "chi": [int((chi_bits >> v) & 1) for v in range(n)],
                    "n_opt": len(opt), "n_good": good, "n_bad": len(bad),
                    "L1": good > 0,
                }
                if not good:
                    rec["COUNTEREXAMPLE_L1"] = True
                if bad:
                    # только сырые записи (инварианты отозваны)
                    rec["bad_optimizers"] = [
                        {"rows_hex": [hex(r) for r in rows],
                         "last": list(last)} for rows, last in bad]
                    stats["bad"] += len(bad)
                # §4: классификация каждого оптимума
                cls = [classify_optimizer(rows, b, H, C, n, chi_bits)
                       for rows, _ in opt]
                rec["classify"] = cls
                rec["COUNTEREXAMPLE_STRUCT"] = any(
                    not (c["canonical_A"] or c["base_plus_cell_B"])
                    for c in cls)
                # семейства свидетелей
                wA = wB = None
                for t in trees(n):
                    tc = set()
                    cells_of_tree(t, 0, n - 1, tc)
                    if wA is None:
                        wA = family_A(tc, b, H, C, n, chi_bits)
                    if wB is None:
                        wB = family_B(tc, b, H, C, n, chi_bits)
                    if wA and wB:
                        break
                rec["witness_A"] = wA
                rec["witness_B"] = wB
                rec["FAIL_no_witness"] = not (wA or wB)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
        print(f"[{tag}] b={b} r1={stats['r1']} "
              f"({time.time()-t0:.0f}s)", flush=True)


def regression_test():
    """b=(0,0,0,0), chi={2}, H=3: (A) обязан принять свидетеля."""
    b = (0, 0, 0, 0)
    H, C, n = 3, 3, 4
    chi_bits = 1 << 2
    wA = wB = None
    for t in trees(n):
        tc = set()
        cells_of_tree(t, 0, n - 1, tc)
        if wA is None:
            wA = family_A(tc, b, H, C, n, chi_bits)
        if wB is None:
            wB = family_B(tc, b, H, C, n, chi_bits)
    ok = wA is not None
    return {"regression": "b=0000 chi={2} H=3",
            "witness_A_accepted": ok,
            "witness_A": wA, "witness_B": wB,
            "FAIL": not ok}


def main():
    t0 = time.time()
    reg = regression_test()
    print("регрессионный тест:", "OK" if not reg["FAIL"] else "FAIL",
          flush=True)
    fh = open(OUT / "r1_bruteforce.jsonl", "w")
    fh.write(json.dumps({"regression_test": reg}, ensure_ascii=False)
             + "\n")
    stats = defaultdict(int)
    slack2 = []
    for n in (4, 5):
        scan_space(n, (0, 1, 2), f"N{n}_012", fh, t0, stats, slack2)
    scan_space(6, (0, 1, 2), "N6_012", fh, t0, stats, slack2)
    scan_space(6, (0, 1), "N6_01", fh, t0, stats, slack2)
    scan_space(7, (0, 1), "N7_01", fh, t0, stats, slack2)
    fh.close()
    print(f"\nИТОГ {time.time()-t0:.0f}s: {dict(stats)} "
          f"slack>=2 examples: {len(slack2)}", flush=True)

    recs = [json.loads(l) for l in open(OUT / "r1_bruteforce.jsonl")]
    recs = [r for r in recs if "space" in r]
    ce = [r for r in recs if r.get("COUNTEREXAMPLE_L1")]
    ces = [r for r in recs if r.get("COUNTEREXAMPLE_STRUCT")]
    fails = [r for r in recs if r.get("FAIL_no_witness")]
    lines = [
        "# Brute-force r=1 (исправленные фильтры 2026-11-30)", "",
        f"Регрессионный тест (b=(0,0,0,0), chi={{2}}, H=3): "
        f"{'OK' if not reg['FAIL'] else 'FAIL'}",
        f"Конфигураций r=1: {len(recs)}; нарушений (L1): {len(ce)}; "
        f"контрпримеров структурной классификации: {len(ces)}; "
        f"FAIL (нет свидетеля A/B): {len(fails)}; "
        f"плохих оптимизаторов (сырые): {stats['bad']}; "
        f"примеров slack>=2: {len(slack2)}.",
        f"Время: {time.time()-t0:.0f} с.",
        "",
        "## Контрпримеры / FAIL (сырые записи)", "",
    ]
    for r in (ce + ces + fails)[:10]:
        lines.append(json.dumps(r, ensure_ascii=False)[:600])
    (OUT / "r1_bruteforce_report.md").write_text(
        "\n".join(lines) + "\n")
    json.dump(slack2, open(OUT / "r1_slack2_examples.json", "w"),
              ensure_ascii=False)
    print("\n".join(lines[:6]))


if __name__ == "__main__":
    main()
