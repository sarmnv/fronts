"""TallBoundary: вращательная обструкция (задание теоретика 2026-12-02,
второе).  Использует существующие 421 записей dr_tallboundary.jsonl.

Для каждой записи перебираются ВСЕ префиксные R-вращения (span внутри
[0, a-1]) исходного дерева.  Для каждого:
  - понижает ли Q = o_{a-2} и/или o_a;
  - сохраняет ли D = H и tagged-критичность (q-допустимость по каждому v);
  - даёт ли K_R = 1 и d >= 2;
  - полный сертификат леммы 21 (U_R<=U_T, V_R<=V_T, q-допустимость,
    K_R = K_T - eps, d >= eps+1);
  - при отсутствии сертификата — точная обструкция:
    no_Q_drop | no_o_a_drop | admissibility_lost | K_not_reduced |
    interface_grows | small_d.

Сравнение трёх классов: зональные 30 / внезональные с lower-side
альтернативой / внезональные без неё.

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_tb_obstruction.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import dr_core as dr
from dr_some_min_atlas import to_labeled
from dr_rotutil import (rotations_pos, rotation_interface, step_metrics,
                        step_certificate)

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")
SRC = OUT / "dr_tallboundary.jsonl"
JSONL = OUT / "dr_tb_obstruction.jsonl"
REPORT = OUT / "dr_tb_obstruction_report.md"

_O: dict = {}


def oracle_for(b):
    if b not in _O:
        _O[b] = dr.ProfileOracle(b)
    return _O[b]


def analyze(rec):
    b = tuple(rec["b"])
    H, a = rec["H"], rec["a"]
    n = len(b)
    o = oracle_for(b)
    by_depths = {tuple(tr[1]): tr[0] for tr in o.wd.trees}
    t = to_labeled(by_depths[tuple(rec["depths"])], 0, n - 1)
    m_T = step_metrics(t, b, H, rec["v_used"])
    K_T = m_T["K"]
    _, o_T = dr.eval_int(dr.cells_to_rows(
        __import__("dr_some_min_atlas").labeled_cells(t)[0], n), b)
    Q0, oa0 = o_T[a - 2], o_T[a]

    rots = []
    for t2, pos, drc, span in rotations_pos(t):
        if drc != "R" or span[1] > a - 1:
            continue
        it = rotation_interface(t, t2, pos, drc, b, H)
        m_R = step_metrics(t2, b, H, rec["v_used"])
        cert = step_certificate(it, drc, m_T, m_R)["R_CERT"]
        # q-допустимость по всем v записи
        adm_by_v = {}
        for vv in rec["vs"]:
            from dr_rotutil import step_metrics as sm
            mv = sm(t2, b, H, vv)
            adm_by_v[str(vv)] = mv["q_admissible"]
        Q1, oa1 = it["outputs_after"][a - 2], it["outputs_after"][a]
        if cert:
            reason = "cert"
        elif not (it["u_le"] and it["v_le"]):
            reason = "interface_grows"
        elif Q1 == Q0 and oa1 == oa0:
            reason = "no_prefix_drop"
        elif not all(adm_by_v.values()):
            reason = "admissibility_lost"
        elif m_R["K"] == K_T:
            reason = "K_not_reduced"
        elif it["d"] < 2:
            reason = "small_d"
        else:
            reason = "other"
        rots.append({"pos": list(pos), "span": list(span),
                     "eps": it["eps"],
                     "Q_before": Q0, "Q_after": Q1,
                     "o_a_before": oa0, "o_a_after": oa1,
                     "D_R": m_R["D"], "K_R": m_R["K"], "B_R": m_R["B"],
                     "p_H_R": m_R["p_H"], "d": it["d"],
                     "side_R": m_R["side"],
                     "q_admissible_by_v": adm_by_v,
                     "u_le": it["u_le"], "v_le": it["v_le"],
                     "formula_ok": it["formula_ok"],
                     "cert": bool(cert), "reason": reason})

    certs = [r for r in rots if r["cert"]]
    zone = rec["delta_zone"] == 0
    cls = ("zone" if zone else
           "nonzone_with_alt" if rec["sdic_alternative_all_v"]
           else "nonzone_no_alt")
    return {"b": rec["b"], "H": H, "vs": rec["vs"], "a": a,
            "depths": rec["depths"], "delta_zone": rec["delta_zone"],
            "class": cls, "K_T": K_T, "Q0": Q0, "o_a0": oa0,
            "n_prefix_R": len(rots), "n_cert": len(certs),
            "cert_spans": [r["span"] for r in certs],
            "rotations": rots}


def main():
    t0 = time.time()
    recs = [json.loads(l) for l in open(SRC)]
    out = []
    for i, r in enumerate(recs):
        out.append(analyze(r))
        if (i + 1) % 50 == 0:
            print(f"{i+1}/{len(recs)}, {time.time()-t0:.0f}s", flush=True)
    with open(JSONL, "w") as fh:
        for c in out:
            fh.write(json.dumps(c) + "\n")

    by_cls = {}
    for c in out:
        by_cls.setdefault(c["class"], []).append(c)
    lines = ["# TallBoundary: вращательная обструкция", ""]
    for cls, items in sorted(by_cls.items()):
        with_cert = sum(1 for c in items if c["n_cert"] > 0)
        lines.append(f"## {cls}: {len(items)} записей, с сертификатом "
                     f"леммы 21: {with_cert}")
        reasons = Counter()
        for c in items:
            rs = {r["reason"] for r in c["rotations"]}
            if c["n_cert"] == 0:
                for rr in rs:
                    reasons[rr] += 1
                if not c["rotations"]:
                    reasons["no_prefix_R_at_all"] += 1
        lines.append(f"- обструкции записей без сертификата "
                     f"(с пересечениями): {dict(reasons)}")
        spans = Counter(tuple(s) for c in items for s in c["cert_spans"])
        if spans:
            lines.append(f"- span'ы сертификатов: {dict(spans)}")
        # полнота per-rotation сводки
        rot_reasons = Counter(r["reason"] for c in items
                              for r in c["rotations"])
        lines.append(f"- все префиксные R-вращения по исходам: "
                     f"{dict(rot_reasons)}")
        lines.append("")
    lines.append(f"- время: {time.time()-t0:.0f}s")
    REPORT.write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
