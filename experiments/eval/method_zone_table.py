"""Method x zone applicability table (report Table).

For a profile: classify the certified spectrum into the four zones
(deficiency / equality class / intermediate / strict tail), then run
every method against the delays of each zone and record how many
delays it answers, with what guarantee, and how long it takes.

Cell legend:
  n/m<mark>  -- n of m zone delays answered, <mark> = guarantee
  ~  uncertified estimate (constructor / open formula)
  ok certified (LP certificate, theorem + replay, or proven DP)
  -- method does not apply to this zone (by construction)
  0  zone is empty for this profile

Methods:
  lp_exact    certified_point      -- general exact oracle (all zones)
  lp_budget   certified_budget_point -- general budget oracle (all zones)
  lin_dp      integer Lin-DP       -- deficiency only; budget value is
                                      optimal (Lin theorem), exact value
                                      is an uncertified candidate
  lin_real    real Lin-DP          -- deficiency only; all values are
                                      uncertified estimates
  tail        exact_tail_front     -- strict tail only; proven for
                                      integer profiles, the real case is
                                      the OPEN tail formula (estimate)
  lattice     equality_front       -- equality class only; Snir identity
                                      + replay (certified, both cases)
"""
import sys, time, json, math
from fractions import Fraction as Fr

sys.path.insert(0, "/home/work/DSE/fronts/src")

from fronts.classify import classify
from fronts.build import equality_front
from fronts.charge_lp.exact_front import certified_point, certified_budget_point
from fronts.constructors.real_lin import lin_candidate
from fronts.tail_exact import exact_tail_front

CERTIFIED = {"certified_without_critical", "certified_without_search",
             "exact_fallback", "budget_fallback"}
ZONES = ["deficiency", "equality", "intermediate", "tail"]
ZHEAD = ["зона дефекта", "класс равенства", "промежуточные", "хвост"]
TIMEOUT = 10.0


def _timed(fn):
    t0 = time.monotonic()
    out = fn()
    return out, time.monotonic() - t0


def cell_lp(a, delays, exact):
    if not delays:
        return "0"
    cert = est = 0
    t0 = time.monotonic()
    for d in delays:
        rec = (certified_point if exact else certified_budget_point)(
            a, d, timeout_s=TIMEOUT)
        if rec["status"] in CERTIFIED:
            cert += 1
        elif rec.get("cost") is not None and math.isfinite(rec["cost"]):
            est += 1                      # open point with incumbent only
    dt = time.monotonic() - t0
    mark = "ok" if cert == len(delays) else "~"
    return f"{cert + est}/{len(delays)}{mark} {dt:.2f}s"


def cell_lin(a, delays, integer):
    """Lin row. Lin-DP is a GENERAL solver (queriable at any D); the
    pipeline only spends it in the deficiency band because the zone
    algorithms answer elsewhere cheaper.  Here it is measured in every
    zone: budget value, exact value, and whether the call capped out.
    Guarantee: integer budget is optimal by Lin's theorem (replay-guarded),
    integer exact and everything real is an uncertified estimate."""
    if not delays:
        return "0"
    nb = ne = cap = 0
    t0 = time.monotonic()
    for d in delays:
        b = lin_candidate(a, d, exact=False, max_calls=300_000)
        if b is None:
            cap += 1
        else:
            nb += 1
        e = lin_candidate(a, d, exact=True, max_calls=300_000)
        if e is not None:
            ne += 1
    dt = time.monotonic() - t0
    c = f" cap={cap}" if cap else ""
    if integer:
        return f"{nb}/{len(delays)} budget ok, {ne}/{len(delays)} exact~ {dt:.2f}s{c}"
    return f"{nb}/{len(delays)} budget~, {ne}/{len(delays)} exact~ {dt:.2f}s{c}"


def cell_tail(a, delays, integer):
    if not delays:
        return "0"
    (pts, dt) = _timed(lambda: exact_tail_front(a))
    got = {d for d, _ in pts}
    hit = sum(1 for d in delays if d in got)
    mark = "ok" if integer else "~"   # real case = OPEN formula (audit only)
    return f"{hit}/{len(delays)}{mark} {dt:.3f}s"


def cell_lattice(a, delays):
    if not delays:
        return "0"
    (pts, dt) = _timed(lambda: equality_front(a))
    hit = sum(1 for p in pts if p.D in set(delays))
    return f"{hit}/{len(delays)}ok {dt:.3f}s"


def evaluate(a, name, integer):
    zm = classify(a)
    by_zone = {z: zm.of_zone(z) for z in ZONES}
    row = {"profile": name, "n": len(a),
           "zones": {z: len(d) for z, d in by_zone.items()}}
    table = {}
    table["lp_exact"] = [cell_lp(a, by_zone[z], exact=True) for z in ZONES]
    table["lp_budget"] = [cell_lp(a, by_zone[z], exact=False) for z in ZONES]
    table["lin"] = [cell_lin(a, by_zone[z], integer) for z in ZONES]
    table["tail"] = ["--", "--", "--",
                     cell_tail(a, by_zone["tail"], integer)]
    table["lattice"] = ["--",
                        cell_lattice(a, by_zone["equality"]),
                        "--", "--"]
    return row, table


def render(panels):
    out = []
    for title, rows in panels:
        out.append(f"### {title}\n")
        out.append("| метод | " + " | ".join(ZHEAD) + " |")
        out.append("|---|" + "---|" * len(ZHEAD))
        for prof, table in rows:
            out.append(f"| **{prof}** | | | | |")
            for method, cells in table.items():
                out.append(f"| {method} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def main():
    int_profiles = {
        "uniform": (0,) * 8,
        "rand":    (0, 1, 2, 0, 1, 0, 2, 1),
        "late":    (0,) * 6 + (3,) * 2,
    }
    rat_profiles = {
        "uniform+½": tuple(Fr(1, 2) for _ in range(8)),
        "rand+½mix": tuple(Fr(x) + (Fr(1, 2) if i % 2 else 0)
                           for i, x in enumerate((0, 1, 2, 0, 1, 0, 2, 1))),
        "late+½":    tuple(Fr(0) for _ in range(6)) + (Fr(7, 2),) * 2,
    }
    panels, dump = [], {}
    for title, profs, integer in (
            ("целочисленные профили", int_profiles, True),
            ("вещественные профили", rat_profiles, False)):
        rows = []
        for name, a in profs.items():
            a = tuple(Fr(x) for x in a)
            row, table = evaluate(a, name, integer)
            rows.append((name, table))
            dump[name] = {"integer": integer, "zones": row["zones"],
                          "table": table}
            print(f"[done] {name}: zones={row['zones']}", flush=True)
        panels.append((title, rows))
    md = render(panels)
    print("\n" + md)
    with open("/home/work/DSE/fronts/experiments/eval/method_zone_table.md", "w") as fh:
        fh.write("# Method x zone table (N=8)\n\n" + md)
    with open("/home/work/DSE/fronts/experiments/eval/method_zone_table.json", "w") as fh:
        json.dump(dump, fh, ensure_ascii=False, indent=1)
    print("\nsaved: experiments/eval/method_zone_table.{md,json}")


if __name__ == "__main__":
    main()
