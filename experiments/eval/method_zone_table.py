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
  lin_dp      ORIGINAL integer Lin-DP (Lin et al., DAC 2024): general
              solver, measured in all zones; budget value optimal by
              theorem, exact value is an uncertified candidate;
              INAPPLICABLE to rational profiles (--)
  lin_real    real-rational Lin-DP (OUR generalization to Fraction
              levels): general solver, measured in all zones on both
              profile kinds; every value is an uncertified estimate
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


def _real_lin_value(a, D, exact, max_calls=300_000):
    """Force the REAL-rational Lin solver (our generalization), even on
    integer profiles -- lin_candidate() would dispatch those to the
    original integer Lin-DP, which is a different algorithm."""
    from fronts.constructors.lin_exact import exact_lin_candidate
    from fronts.constructors.real_lin import RealLinSolver, _reconstruct, \
        cells_to_cellmap, INF
    from fronts.cellmap.model import F, evaluate_rows, legalize

    a = tuple(F(x) for x in a)
    D = F(D)
    if exact:
        return exact_lin_candidate(a, D, max_calls=max_calls)
    solver = RealLinSolver(a, max_calls=max_calls)
    try:
        best = solver.solve(len(a), D, (D,), offset=0)
        if best >= INF:
            return None
        cells = _reconstruct(solver, len(a), D, offset=0)
        M = cells_to_cellmap(len(a), cells)
    except Exception:
        return None
    rows = [sum(1 << u for u in range(len(a)) if M[v][u])
            for v in range(len(a))]
    for x in range(len(a)):
        rows[x] |= 1 | (1 << x)
    rows = legalize(rows)
    try:
        cost, outputs, _ = evaluate_rows(rows, a)
    except ValueError:
        return None
    if max(outputs) > D:
        return None
    return cost, tuple(rows)


def cell_lin_dp(a, delays):
    """Original INTEGER Lin-DP (Lin et al. DAC 2024).  General solver,
    queriable at any D; the pipeline only spends it in the deficiency
    band because zone algorithms answer elsewhere cheaper.  Budget value
    is size-optimal by Lin's theorem (replay-guarded); the exact-delay
    value is an uncertified candidate (no exactness theorem)."""
    if not delays:
        return "0"
    from fronts.constructors.lin_dp import lin_int_candidate
    nb = ne = cap = 0
    t0 = time.monotonic()
    for d in delays:
        try:
            b = lin_int_candidate(a, d, exact=False, max_calls=300_000)
            e = lin_int_candidate(a, d, exact=True, max_calls=300_000)
        except ValueError:
            return "n/a"          # fractional input: algorithm inapplicable
        if b is None:
            cap += 1
        else:
            nb += 1
        if e is not None:
            ne += 1
    dt = time.monotonic() - t0
    c = f" cap={cap}" if cap else ""
    return f"{nb}/{len(delays)} budget ok, {ne}/{len(delays)} exact~ {dt:.2f}s{c}"


def cell_lin_real(a, delays):
    """Real-rational Lin-DP (OUR generalization of AP2 to Fraction
    levels; Theorem-1 pruning unproved over the reals).  Applicable to
    integer profiles too, but every value is an uncertified estimate."""
    if not delays:
        return "0"
    nb = ne = cap = 0
    t0 = time.monotonic()
    for d in delays:
        b = _real_lin_value(a, d, exact=False)
        if b is None:
            cap += 1
        else:
            nb += 1
        e = _real_lin_value(a, d, exact=True)
        if e is not None:
            ne += 1
    dt = time.monotonic() - t0
    c = f" cap={cap}" if cap else ""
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
    # lin_dp (original integer algorithm) is inapplicable to rational
    # profiles; lin_real (our real-rational generalization) runs on both
    table["lin_dp"] = ([cell_lin_dp(a, by_zone[z]) for z in ZONES]
                       if integer else ["--"] * 4)
    table["lin_real"] = [cell_lin_real(a, by_zone[z]) for z in ZONES]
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
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    global TIMEOUT
    if len(sys.argv) > 2:
        TIMEOUT = float(sys.argv[2])
    rng = __import__("random").Random(7)
    # Zone-diverse shapes: uniform/late have an EMPTY deficiency band at
    # N>=12 (D_eq == d_min there); head/bell raise D_eq above d_min.
    int_profiles = {
        "head":       (4,) + (0,) * (n - 1),
        "rand_dense": (3, 0, 2, 1, 3, 0, 1, 2, 0, 3, 1, 2)[:n]
                      if n <= 12 else tuple(rng.choice([0, 1, 2, 3])
                                            for _ in range(n)),
        "bell":       tuple(min(i, n - 1 - i, 4) for i in range(n)),
    }
    rat_profiles = {
        "head+½":     (Fr(9, 2),) + (Fr(0),) * (n - 1),
        "rand+½mix":  tuple(Fr(x) + (Fr(1, 2) if i % 2 else 0)
                            for i, x in enumerate(int_profiles["rand_dense"])),
        "bell+½":     tuple(Fr(min(i, n - 1 - i, 4))
                            + (Fr(1, 2) if i % 3 == 0 else 0)
                            for i in range(n)),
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
    base = f"/home/work/DSE/fronts/experiments/eval/method_zone_table_N{n}"
    with open(base + ".md", "w") as fh:
        fh.write(f"# Method x zone table (N={n})\n\n" + md)
    with open(base + ".json", "w") as fh:
        json.dump({"N": n, **dump}, fh, ensure_ascii=False, indent=1)
    print(f"\nsaved: experiments/eval/method_zone_table_N{n}.{{md,json}}")


if __name__ == "__main__":
    main()
