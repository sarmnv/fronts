"""Потоковый анализ атласа LockedExtractionMap (можно по частичному файлу).

Считает состав атласа и вердикты L1-L5 по записям на момент чтения.
Run: .venv/bin/python -u experiments/eval/dr_lem_atlas_analyze.py [path]
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        OUT / "dr_locked_extraction_atlas.jsonl"
    comp = Counter()
    sym_max = {}
    sym_hist = Counter()
    l4_K = l4_Phi = l4_tot = 0
    l5_dom = l5_tot = 0
    l1_groups = defaultdict(set)
    l3_pref = Counter()
    l3_common_frac = []
    gam = Counter()
    n_total = 0
    boundary_examples = []
    with path.open() as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue          # недописанная хвостовая строка
            n_total += 1
            n = len(rec["b"])
            T = rec["T"]
            comp[f"N={n}"] += 1
            comp[f"rho={min(rec['rho'], 3)}"] += 1
            comp[f"piq={max(-1, min(T['pi_minus_q'], 3))}"] += 1
            comp[f"k={min(T['locked']['k'], 3)}"] += 1
            comp[f"Phi={min(T['Phi'], 3)}"] += 1
            comp[f"nzd>1={rec['n_zd'] > 1}"] += 1
            gam[str(T.get("gamma"))] += 1
            if T["pi_minus_q"] == 0 and len(boundary_examples) < 5:
                boundary_examples.append(
                    {"b": rec["b"], "H": rec["H"], "v": rec["v"],
                     "q_v": rec["q_v"], "rho": rec["rho"],
                     "T_rows": T["rows"], "T_BKR": [T["B"], T["K"],
                                                    T["R"]],
                     "n_mins": rec.get("n_minimizers")})
            for W in rec["minimizers"]:
                l4_tot += 1
                dlt_T = T["B"] - rec["C"]
                dlt_W = W["B"] - rec["C"]
                pred_K = T["pi"] + (dlt_T + T["K"]) - (dlt_W + W["K"])
                pred_Phi = T["pi"] + (dlt_T + T["Phi"]) \
                    - (dlt_W + W["Phi"])
                l4_K += int(pred_K == W["pi"])
                l4_Phi += int(pred_Phi == W["pi"])
                sd = W["diff"]["symdiff"]
                sym_max[n] = max(sym_max.get(n, 0), sd)
                sym_hist[min(sd, 10)] += 1
                key = (n, tuple(rec["b"]), rec["H"], rec["v"],
                       dlt_T, T["Phi"])
                l1_groups[key].add(sd)
                pa = W["diff"]["prefix_agree"]
                l3_pref["full" if pa == n else
                        ("ge_half" if pa * 2 >= n else "lt_half")] += 1
                l3_common_frac.append(
                    W["diff"]["common_cells"] /
                    max(1, W["diff"]["common_cells"] + sd // 2))
            pds = [tuple(W["pd"]) for W in rec["minimizers"]]
            for idx in range(len(pds)):
                l5_tot += 1
                pdw = pds[idx]
                dominated = any(
                    all(a <= bb for a, bb in zip(pdo, pdw))
                    and any(a < bb for a, bb in zip(pdo, pdw))
                    for j, pdo in enumerate(pds) if j != idx)
                l5_dom += int(not dominated)
    l1_conflict = sum(1 for st in l1_groups.values() if len(st) > 1)
    res = {
        "records": n_total,
        "composition": dict(sorted(comp.items())),
        "gamma_status": dict(gam),
        "L1_groups": len(l1_groups),
        "L1_conflict_groups": l1_conflict,
        "L1_conflict_frac": l1_conflict / max(1, len(l1_groups)),
        "L2_symdiff_max_by_N": sym_max,
        "L2_symdiff_hist(>=10 capped)": dict(sorted(sym_hist.items())),
        "L3_prefix_agree": dict(l3_pref),
        "L3_common_frac_avg":
            sum(l3_common_frac) / max(1, len(l3_common_frac)),
        "L4_identity_G_eq_K": f"{l4_K}/{l4_tot}",
        "L4_identity_G_eq_Phi": f"{l4_Phi}/{l4_tot}",
        "L5_nondominated": f"{l5_dom}/{l5_tot}",
        "boundary_examples": boundary_examples,
    }
    print(json.dumps(res, indent=1, ensure_ascii=False))
    (OUT / "dr_locked_extraction_analysis_partial.json").write_text(
        json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()