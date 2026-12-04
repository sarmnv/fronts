"""Параллельная версия lasttree-статистики для списка задач
(задание 3 теоретика: 2138 новых незональных задач адресного корпуса).

Пул воркеров по профилям b (oracle кэшируется внутри воркера);
классы ALL_MIN / SOME_MIN / NO_MIN; при NO_MIN — немедленный полный
сертификат в отдельный файл.

Run: ulimit -v 8388608 && .venv/bin/python -u experiments/eval/dr_lasttree_par.py \
         experiments/eval/intermediate_pilot/dr_targeted_new_tasks.json _targeted
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import dr_core as dr

OUT = Path("/home/work/DSE/fronts/experiments/eval/intermediate_pilot")

_ORACLE = {}


def oracle_for(b):
    if b not in _ORACLE:
        _ORACLE[b] = dr.ProfileOracle(b)
    return _ORACLE[b]


def process_profile(job):
    """Один профиль b: все его (H, v) задачи."""
    b, hv_list = job
    b = tuple(b)
    o = oracle_for(b)
    recs = []
    for v in sorted({v for _, v in hv_list}):
        bplus = tuple(x + (1 if i == v else 0) for i, x in enumerate(b))
        delays = o.net_delays()
        dplus = [max(dr.eval_int(rows, bplus)[1])
                 for _, rows, _, _ in o.wd.nets]
        by_h = defaultdict(list)
        for (cost, rows, cmask, ltm), d, dp in zip(o.wd.nets, delays, dplus):
            H = dp - 1
            if d <= H:
                by_h[H].append((cost, ltm))
        min_masks = {}
        for H in sorted({H for H, vv in hv_list if vv == v}):
            cands = by_h.get(H, [])
            if not cands:
                continue
            best = min(c for c, _ in cands)
            ltms = {ltm for c, ltm in cands if c == best}
            if H not in min_masks:
                mins, _ = o.minimizers(H, v)
                min_masks[H] = {tr[5] for tr in o.wd.trees
                                if tuple(tr[2]) in
                                {tuple(m.rows) for m in mins}}
            mm = min_masks[H]
            n_min = sum(1 for ltm in ltms if ltm in mm)
            cls = ("ALL_MIN" if n_min == len(ltms)
                   else "NO_MIN" if n_min == 0 else "SOME_MIN")
            rec = {
                "b": list(b), "H": H, "v": v, "s_tagged": best,
                "n_optimal_lasttrees": len(ltms),
                "n_minimizer_lasttrees": n_min, "class": cls,
                "nonmin_lasttree_depths": [
                    list(next(tr[1] for tr in o.wd.trees if tr[5] == ltm))
                    for ltm in ltms if ltm not in mm][:4],
            }
            if cls == "NO_MIN":
                rec["optimal_rows"] = [
                    [hex(x) for x in rows]
                    for (cost, rows, cmask, ltm)
                    in o.wd.nets
                    if cost == best][:8]
            recs.append(rec)
    return recs


def main():
    tasks_file, suffix = sys.argv[1], sys.argv[2]
    by_b = defaultdict(list)
    for b, H, v in json.load(open(tasks_file)):
        by_b[tuple(b)].append((H, v))
    jobs = sorted(by_b.items())
    print(f"профилей: {len(jobs)}, задач: "
          f"{sum(len(x) for x in jobs)}", flush=True)

    t0 = time.time()
    stats = defaultdict(int)
    fh = open(OUT / f"dr_lasttree{suffix}.jsonl", "w")
    certs = open(OUT / f"dr_lasttree{suffix}_nomin.jsonl", "w")
    done = 0
    with mp.Pool(5) as pool:
        for recs in pool.imap_unordered(process_profile, jobs,
                                        chunksize=4):
            for r in recs:
                stats[r["class"]] += 1
                fh.write(json.dumps(r) + "\n")
                if r["class"] == "NO_MIN":
                    certs.write(json.dumps(r) + "\n")
                    certs.flush()
                    print(f"!!! NO_MIN: b={r['b']} H={r['H']} v={r['v']}",
                          flush=True)
            done += 1
            if done % 50 == 0:
                fh.flush()
                print(f"{done}/{len(jobs)} профилей, "
                      f"{time.time()-t0:.0f}s", flush=True)
    fh.close()
    certs.close()
    total = sum(stats.values())
    print(f"\nзадач: {total}")
    for k in ("ALL_MIN", "SOME_MIN", "NO_MIN"):
        print(f"  {k}: {stats[k]} "
              f"({100*stats[k]/max(total,1):.1f}%)")
    print(f"время {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
