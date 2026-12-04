"""Пакет для теоретика (задание 3 от 2026-12-02):

1. Оптимальные tagged CellMap для всех 24 нарушающих (b,H,v) из
   dr_certificates.json: все сети минимального tagged exact-размера,
   их последние деревья, принадлежность последнего дерева множеству
   q-минимизаторов.
2. Сводная таблица семейства b=(0,h,h-1,0,...,0), H=h+2, N=5..7:
   q, Delta, s^=, деревья-минимизаторы (глубины), B,K,S,gamma, ремонты.

Run: .venv/bin/python -u experiments/eval/dr_package.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import dr_core as dr
from dr_db_delta_scan import s_tagged_all_H

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")
CERTS = OUT / "dr_certificates.json"
PKG = OUT / "dr_package.json"
REPORT = OUT / "dr_package_report.md"


def optimal_tagged_nets(o: dr.ProfileOracle, H: int, v: int):
    """Все tagged exact-сети минимального размера (прямой TB-перебор)."""
    bplus = tuple(x + (1 if i == v else 0) for i, x in enumerate(o.b))
    best = None
    nets = []
    for cost, rows, cmask, ltm in o.wd.nets:
        d = max(dr.eval_int(rows, o.b)[1])
        if d > H:
            continue
        dp = max(dr.eval_int(rows, bplus)[1])
        if dp != H + 1:
            continue
        if best is None or cost < best:
            best = cost
            nets = [(rows, ltm)]
        elif cost == best:
            nets.append((rows, ltm))
    return best, nets


def main():
    t0 = time.time()
    certs = json.load(open(CERTS))
    seen = {}
    for c in certs:
        seen.setdefault((tuple(c["b"]), c["H"], c["v"]), c)

    pkg = {"violations": [], "family": []}
    lines = ["# Пакет: оптимальные tagged CellMap нарушений и семейство",
             ""]
    for (b, H, v), c in sorted(seen.items()):
        o = dr.ProfileOracle(b)
        s, nets = optimal_tagged_nets(o, H, v)
        mins, q = o.minimizers(H, v)
        min_rows = {tuple(m.rows) for m in mins}
        rec = {
            "b": list(b), "H": H, "v": v,
            "C": c["C"], "Delta": c["Delta"], "q": q, "s_tagged": s,
            "n_optimal": len(nets),
            "optimal": [],
            "minimizers": [
                {"depths": list(m.depths), "tree": m.tree,
                 "B": m.B, "K": m.K, "S": m.S, "gamma": m.gamma,
                 "repairs": [[list(x) for x in r] for r in m.repairs]}
                for m in mins],
        }
        for rows, ltm in nets:
            # последнее дерево сети: дерево с совпадающей proper-маской
            base = [tr for tr in o.wd.trees if tr[5] == ltm]
            is_min = any(tuple(tr[2]) in min_rows for tr in base)
            rec["optimal"].append({
                "rows": [hex(r) for r in rows],
                "cost": sum(r.bit_count() - 1 for r in rows),
                "last_tree_depths": list(base[0][1]) if base else None,
                "last_tree_is_q_minimizer": is_min,
            })
        pkg["violations"].append(rec)
        lines.append(
            f"## b={b} H={H} v={v}: Delta={c['Delta']} q={q} s^=={s}, "
            f"оптимумов {len(nets)}, последнее дерево q-минимизатор "
            f"у всех: {all(x['last_tree_is_q_minimizer'] for x in rec['optimal'])}")
        for x in rec["optimal"]:
            lines.append(f"- rows {x['rows']}, d_T={x['last_tree_depths']}")
    print(f"нарушения: {len(pkg['violations'])}, "
          f"{time.time()-t0:.0f}s", flush=True)

    # семейство
    lines.append("\n# Семейство b=(0,h,h-1,0,...,0), H=h+2\n")
    lines.append("| N | h | v | Delta | q | s^= | min(g-K) | деревья (d_T; B,K,S,gamma) |")
    lines.append("|---|---|---|-------|---|-----|----------|------------------------------|")
    for n in (5, 6, 7):
        for h in range(2, 9):
            b = (0, h, h - 1) + (0,) * (n - 3)
            H = h + 2
            if H - 0 > n - 1:
                continue
            o = dr.ProfileOracle(b)
            st = s_tagged_all_H(o, 3)
            for v in (3, 4):
                if v >= n:
                    continue
                mins, q = o.minimizers(H, v)
                if not mins:
                    continue
                D = o.Delta(H)
                gk = min(m.gamma - m.K for m in mins)
                mstr = "; ".join(
                    f"{m.depths}; {m.B},{m.K},{m.S},{m.gamma}"
                    for m in mins)
                lines.append(
                    f"| {n} | {h} | {v} | {D} | {q} | {st.get(H)} | {gk} "
                    f"| {mstr} |")
                pkg["family"].append({
                    "N": n, "h": h, "v": v, "Delta": D, "q": q,
                    "s_tagged": st.get(H), "min_gamma_minus_K": gk,
                    "minimizers": [
                        {"depths": list(m.depths), "tree": m.tree,
                         "B": m.B, "K": m.K, "S": m.S, "gamma": m.gamma,
                         "outputs": list(m.outputs),
                         "repairs": [[list(x) for x in r]
                                     for r in m.repairs]}
                        for m in mins],
                })
    PKG.write_text(json.dumps(pkg, indent=1))
    REPORT.write_text("\n".join(lines))
    print(f"семейство: {len(pkg['family'])} строк; всего "
          f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
