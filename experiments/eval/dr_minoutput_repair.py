"""MinOutputRepair: проверка селекторов min O(T) и lex-min outputs.

Корпус: N=2..7, b in {0..3}^N, все зональные H, все singleton v.
Для каждого tight q_v-минимизатора T:
  - O(T) = sum o_x, side = sum (o_x-H)_+, K = E-H;
  - canonical excess-chain (CanonicalExChain): все кандидаты x_K
    (строки < N-1 с o_x = H+K), спуск x_{i-1} = z_i - 1, z_i — первый
    положительный источник строки x_i;
  - w — как в теореме 15 (первый положительный источник строки x_0,
    иначе w = x_0); маржи alpha_0 = H-2-B_0, alpha_i = H-2-A_i;
  - same-source вставки c_i = (x_i, w) последовательно; после каждой:
    validity, сохранение last tree, фактические outputs (регрессия
    GeneralChainProfile/MarginDeficit);
  - финал: outputs <= H, tagged replay b+e_v == H+1, размер == q_v.
  K=0: ремонт тривиален (canonical exact).

Селекторы: (S1) min O(T); (S2) лексикографический минимум вектора
outputs.  Класс — нарушение селектора, если ни один выбранный
минимизатор не даёт полного exact tagged repair.  Причины отказа:
margin_exhaustion (цепные строки > H) / excess_branch (вне цепи) /
invalid_step / lasttree_changed.

Второй выход: пары минимизаторов с одинаковыми (B,K,side), разными
ячейками и O_bad > O_good; тип repair_pair (bad fails, good works)
или rewrite_pair (оба работают).

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_minoutput_repair.py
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
from fronts.cellmap.model import check_validity
from dr_locked_shared_scan import trees_of, e_prefix, tree_metrics
from dr_promotion_unitorder import tree_from_rows
from dr_obstruction_cores import replay_levels

OUT = ROOT / "experiments/eval/intermediate_pilot"


def first_pos_source(rows, x):
    for y in range(1, x + 1):
        if (rows[x] >> y) & 1:
            return y
    return None


def analyze_minimizer(rec, o, b, H, v, q, n, e):
    """Полный разбор tight минимизатора: метрики, цепи, ремонт."""
    E = max(o)
    K = E - H
    side = sum(max(x - H, 0) for x in o)
    O = sum(o)
    out = {"tree": rec.s, "rows": [hex(r) for r in rec.rows],
           "B": rec.B, "K": K, "side": side, "O": O,
           "outputs": list(o), "works": False, "chains": []}
    if K == 0:
        # canonical уже exact; проверим replay
        okv, _ = check_validity(rec.rows, n)
        bt = tuple(b[i] + (1 if i == v else 0) for i in range(n))
        _, ot = dr.eval_int(rec.rows, bt)
        out["works"] = bool(okv and E <= H and max(ot) == H + 1)
        out["k0_check"] = {"valid": bool(okv),
                           "tagged_max": max(ot)}
        return out
    levels, _ = replay_levels(rec.rows, b)
    xK_cands = [x for x in range(n - 1) if o[x] == H + K]
    bt = tuple(b[i] + (1 if i == v else 0) for i in range(n))
    for xK in xK_cands:
        # спуск цепи
        chain = [xK]
        ok_chain = True
        zs = {}
        while len(chain) <= K:
            xi = chain[-1]
            z = first_pos_source(rec.rows, xi)
            if z is None:
                z = xi              # случай z=x теоремы 15
            zs[xi] = z
            xprev = z - 1
            if o[xprev] != o[xi] - 1:
                ok_chain = False
                break
            chain.append(xprev)
        if not ok_chain or len(chain) != K + 1:
            out["chains"].append({"x_K": xK, "ok_chain": False})
            continue
        chain = chain[::-1]          # x_0 .. x_K
        # w по теореме 15
        assert zs[chain[1]] == chain[0] + 1
        w = first_pos_source(rec.rows, chain[0])
        if w is None:
            w = chain[0]
        B0 = levels[chain[0]][w]
        alphas = [H - 2 - B0]
        A = []
        for i in range(1, K + 1):
            Ai = levels[chain[i]][chain[i - 1] + 1]
            A.append(Ai)
            alphas.append(H - 2 - Ai)
        m_mathfrak = min(alphas[:-1]) if K >= 1 else None
        # последовательные вставки
        rows2 = list(rec.rows)
        steps = []
        step_ok = True
        fail_reason = None
        profile_pred = None
        for i in range(1, K + 1):
            x = chain[i]
            if (rows2[x] >> w) & 1:
                step_ok = False
                fail_reason = "cell_exists"
                break
            rows2[x] |= 1 << w
            rows2t = tuple(rows2)
            okv, _ = check_validity(rows2t, n)
            _, o_now = dr.eval_int(rows2t, b)
            t_now = tree_from_rows(rows2t, n)
            same_tree = (t_now == rec.t)
            d_list = [0] + [max(0, (j - 1) - min(alphas[:j]))
                            for j in range(1, K + 1)]
            d_i = d_list[i]
            pred_xj = {chain[j]: (H + d_list[j] if j < i
                                  else H + d_i + j - i)
                       for j in range(K + 1)}
            match = all(o_now[cj] == pv for cj, pv in pred_xj.items())
            steps.append({"i": i, "cell": [x, w], "valid": bool(okv),
                          "last_tree_ok": bool(same_tree),
                          "chain_outputs": [o_now[cj] for cj in chain],
                          "profile_pred_ok": bool(match)})
            if not okv:
                step_ok = False
                fail_reason = "invalid_step"
                break
            if not same_tree:
                step_ok = False
                fail_reason = "lasttree_changed"
                break
        ch = {"x_K": xK, "chain": chain, "w": w, "B0": B0,
              "z_diagonal": [xi for xi in chain[1:] if zs[xi] == xi],
              "alphas": alphas, "m": m_mathfrak,
              "margin_ok": bool(m_mathfrak is not None
                                and m_mathfrak >= K - 1),
              "steps": steps}
        if step_ok:
            rows2t = tuple(rows2)
            _, o_fin = dr.eval_int(rows2t, b)
            _, o_tag = dr.eval_int(rows2t, bt)
            size = sum(r.bit_count() - 1 for r in rows2t)
            chain_hi = [c for c in chain if o_fin[c] > H]
            other_hi = [x for x in range(n)
                        if o_fin[x] > H and x not in chain]
            success = bool(max(o_fin) <= H and max(o_tag) == H + 1
                           and size == q)
            ch.update({"final_outputs": list(o_fin),
                       "final_tagged_max": max(o_tag),
                       "size": size, "success": success})
            if not success:
                if chain_hi:
                    ch["fail_reason"] = "margin_exhaustion"
                elif other_hi:
                    ch["fail_reason"] = "excess_branch"
                else:
                    ch["fail_reason"] = "tagged_or_size"
            if success:
                out["works"] = True
        else:
            ch["success"] = False
            ch["fail_reason"] = fail_reason
        out["chains"].append(ch)
    return out


def scan_profile(b):
    b = tuple(int(x) for x in b)
    n = len(b)
    trees = trees_of(n)
    outs = [dr.eval_int(rec.rows, b)[1] for rec in trees]
    e = e_prefix(b)
    f = 2 * n - 2 + e[-1]
    h_lo, h_hi = max(b) + 1, f - (n - 1)
    stats = Counter()
    violations = []
    pairs = []
    if h_lo > h_hi:
        return stats, violations, pairs
    for H in range(h_lo, h_hi + 1):
        C = f - H
        zd = [i for i, rec in enumerate(trees)
              if rec.B == C and max(outs[i]) == H]
        if not zd:
            continue
        for v in range(n):
            tagged = [i for i, rec in enumerate(trees)
                      if outs[i][-1] == H and b[v] + rec.depths[v] == H]
            if not tagged:
                continue
            metr = {i: tree_metrics(trees[i], outs[i], e, H)
                    for i in tagged}
            q = min(metr[i]["p_H"] for i in tagged)
            mins = [i for i in tagged if metr[i]["p_H"] == q]
            tight = [i for i in mins if metr[i]["tight"]]
            if len(tight) != len(mins):
                stats["untight_minimizer!"] += 1
            if not tight:
                continue
            stats["classes"] += 1
            active = q > C
            stats["active" if active else "inactive"] += 1
            infos = [analyze_minimizer(trees[i], outs[i], b, H, v, q, n, e)
                     for i in tight]
            for inf in infos:
                stats["mins"] += 1
                stats["mins_works" if inf["works"]
                      else "mins_fails"] += 1
                for ch in inf["chains"]:
                    if ch.get("ok_chain") is False:
                        stats["chain_broken"] += 1
                    elif "fail_reason" in ch:
                        stats["fail_" + ch["fail_reason"]] += 1
                    if "m" in ch and ch.get("m") is not None:
                        stats["margin_ok" if ch["margin_ok"]
                              else "margin_fail"] += 1
                    for st_ in ch.get("steps", []):
                        if not st_["profile_pred_ok"]:
                            stats["PROFILE_PRED_FAIL"] += 1
            sel_O = min(inf["O"] for inf in infos)
            sel_lex = min(tuple(inf["outputs"]) for inf in infos)
            sel1 = [inf for inf in infos if inf["O"] == sel_O]
            sel2 = [inf for inf in infos
                    if tuple(inf["outputs"]) == sel_lex]
            ok1 = any(inf["works"] for inf in sel1)
            ok2 = any(inf["works"] for inf in sel2)
            ok_any = any(inf["works"] for inf in infos)
            stats["selO_ok" if ok1 else "selO_FAIL"] += 1
            stats["selLex_ok" if ok2 else "selLex_FAIL"] += 1
            stats["any_ok" if ok_any else "any_FAIL"] += 1
            if not ok1 or not ok2:
                violations.append({
                    "b": list(b), "H": H, "v": v, "C": C, "q_v": q,
                    "active": bool(active),
                    "Z_rows": [hex(r) for r in trees[zd[0]].rows],
                    "selO_ok": bool(ok1), "selLex_ok": bool(ok2),
                    "any_ok": bool(ok_any),
                    "minimizers": infos})
            # пары same (B,K,side), разные cells, O различается
            bykey = {}
            for i, inf in zip(tight, infos):
                key = (inf["B"], inf["K"], inf["side"])
                bykey.setdefault(key, []).append((i, inf))
            for key, group in bykey.items():
                if len(group) < 2:
                    continue
                group.sort(key=lambda t: t[1]["O"])
                for a in range(len(group)):
                    for c in range(a + 1, len(group)):
                        i1, g1 = group[a]
                        i2, g2 = group[c]
                        if g1["O"] == g2["O"]:
                            continue
                        if g1["rows"] == g2["rows"]:
                            continue
                        typ = None
                        if not g1["works"] and g2["works"]:
                            typ = "repair_pair"
                        elif g1["works"] and g2["works"]:
                            typ = "rewrite_pair"
                        if typ:
                            pairs.append({
                                "type": typ, "b": list(b), "H": H,
                                "v": v, "q_v": q, "BKS": list(key),
                                "O_bad": g2["O"], "O_good": g1["O"],
                                "bad": {"tree": g2["tree"],
                                        "rows": g2["rows"],
                                        "chains": [
                                            {k: c2[k] for k in
                                             ("x_K", "chain", "w",
                                              "alphas", "m",
                                              "fail_reason", "success")
                                             if k in c2}
                                            for c2 in g2["chains"]]},
                                "good": {"tree": g1["tree"],
                                         "rows": g1["rows"],
                                         "alphas": [
                                             c2.get("alphas")
                                             for c2 in g1["chains"]]}})
    return stats, violations, pairs


def main():
    t0 = time.time()
    tot = Counter()
    all_viol, all_pairs = [], []
    for n in range(2, 8):
        profs = list(product((0, 1, 2, 3), repeat=n))
        tn = time.time()
        with Pool(12) as pool:
            for stats, viol, pairs in pool.imap_unordered(
                    scan_profile, profs, chunksize=8):
                tot.update(stats)
                all_viol.extend(viol)
                all_pairs.extend(pairs)
        print(f"N={n}: classes={tot['classes']} "
              f"selO_FAIL={tot['selO_FAIL']} "
              f"selLex_FAIL={tot['selLex_FAIL']} "
              f"mins_fails={tot['mins_fails']} "
              f"({time.time() - tn:.0f}s)", flush=True)
    # минимальные пары
    all_pairs.sort(key=lambda p: (p["type"] != "repair_pair",
                                  len(p["b"]), p["q_v"]))
    rp = [p for p in all_pairs if p["type"] == "repair_pair"][:25]
    wp = [p for p in all_pairs if p["type"] == "rewrite_pair"][:25]
    summary = {"stats": dict(tot),
               "violations": len(all_viol),
               "repair_pairs_total": sum(1 for p in all_pairs
                                         if p["type"] == "repair_pair"),
               "rewrite_pairs_total": sum(1 for p in all_pairs
                                          if p["type"] == "rewrite_pair"),
               "elapsed_s": round(time.time() - t0, 1)}
    with (OUT / "dr_minoutput_repair_violations.jsonl").open("w") as fh:
        for rcd in all_viol:
            fh.write(json.dumps(rcd, ensure_ascii=False) + "\n")
    with (OUT / "dr_minoutput_repair_pairs.jsonl").open("w") as fh:
        for rcd in rp + wp:
            fh.write(json.dumps(rcd, ensure_ascii=False) + "\n")
    (OUT / "dr_minoutput_repair_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()