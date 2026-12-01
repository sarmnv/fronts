"""Front assembly (TODO items 5-6).

Special simple cases (item 5):

- ``equality_front(a)`` -- every equality-class point D_j = D_eq + j with
  size C_max - j, from the replayed one-cell-deletion witness chain
  (no LP, no search; certified by the Snir identity + replay);
- ``tail_front(a)``     -- every strict-tail point via the tree DP
  (2N - 2 - max d_T(0)); sizes only, no witnesses.

Full fronts (item 6): simple cases first, the general DAC1 algorithm
(verified LP bound + replay + complete fallback) only for the remaining
delays (deficiency band and intermediate points of the equality zone):

- ``build_exact_front(a)``  -- exact front over the certified spectrum;
- ``build_budget_front(a)`` -- budget step function: certified budget
  queries left of D_eq, the formula ceil(f - D) on [D_eq, D_ripple],
  N - 1 from D_ripple on.

Every point carries ``certified`` and ``source``; unresolved points keep
``size=None, certified=False`` and are never silently dropped from
``complete=False`` fronts.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from fractions import Fraction

from .cellmap.model import F, ceil_fraction, evaluate_rows
from .classify import classify
from . import thresholds as th

# statuses of the general certified oracle that count as proved
_CERTIFIED_STATUSES = {
    "certified_without_critical",
    "certified_without_search",
    "exact_fallback",
    "budget_fallback",
}


@dataclass
class FrontPoint:
    D: Fraction
    size: int | None
    certified: bool
    source: str                 # equality_lattice | tail_dp | lp_certified |
                                # fallback | open | residual_rejected |
                                # tree_r0_witness | lin_dp_trusted | ...
    status: str = ""
    witness: tuple[int, ...] | None = None
    mode: str = ""              # "exact" | "budget"; set by the builder so a
                                # point record carries its own replay predicate
                                # (exact: D(M)=D, budget: D(M)<=D) even outside
                                # its parent Front
    # certified bracket for unresolved points (open / timeout):
    # ceil(LP lower bound) <= s(D) <= upper; upper is None when no
    # feasible witness was found before the search stopped.
    lower: int | None = None
    upper: int | None = None
    # per-point wall time, seconds (None where not measurable:
    # tail_dp points come from one batch DP run).
    wall_s: float | None = None


@dataclass
class Front:
    profile: tuple[Fraction, ...]
    kind: str                   # "exact" | "budget"
    points: list[FrontPoint]
    thresholds: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return all(p.certified for p in self.points)

    def pareto(self) -> list[FrontPoint]:
        """Strict improvements (delay--size Pareto breakpoints)."""
        out, best = [], math.inf
        for p in sorted(self.points, key=lambda p: p.D):
            if p.size is not None and p.size < best:
                out.append(p)
                best = p.size
        return out


def _thresholds_dict(p) -> dict:
    zone = th.equality_zone(p, with_witnesses=False)
    return {"d_min": str(th.d_min(p)), "d_eq": str(zone["D_eq"]),
            "d_ripple": str(zone["D_ripple"]), "d_max": str(th.d_max(p)),
            "c_max": zone["C_max"], "f": str(zone["f"])}


# --------------------------------------------------------------- item 5

def equality_front(a) -> list[FrontPoint]:
    """All equality-class points (D_j, C_max - j) with replayed witnesses."""
    import time as _time
    p = tuple(F(x) for x in a)
    _t0 = _time.perf_counter()
    zone = th.equality_zone(p, with_witnesses=True)
    d_eq, c_max, f = zone["D_eq"], zone["C_max"], zone["f"]
    out = []
    _share = (_time.perf_counter() - _t0) / max(1, len(zone["chain"]))
    for j, w in enumerate(zone["chain"]):
        d = d_eq + j
        cost, outputs, _ = evaluate_rows(list(w["rows"]), p)
        if max(outputs) != d or cost != c_max - j or cost + d != f:
            raise RuntimeError(f"equality witness failed replay at D={d}")
        out.append(FrontPoint(D=d, size=cost, certified=True,
                              source="equality_lattice",
                              status="snir_identity+replay",
                              witness=tuple(w["rows"]), wall_s=_share))
    return out


def tail_front(a, with_witnesses: bool = False) -> list[FrontPoint]:
    """All strict-tail points via the tree DP.

    with_witnesses=True attaches a network to every tail point:
    integer profiles -- the proven R(x,c) family (source
    "integer_tail_Rxc"); rational profiles -- the canonical network of
    the recovered maximizer (source "real_tail_canonical"): theorem 1 +
    caterpillar normal form + trunk lemma, fully proven, so these
    points are certified, not estimates.  Every network is
    replay-verified against the tree-DP size and the exact delay.
    """
    from .tail_exact import exact_tail_front

    p = tuple(F(x) for x in a)
    pts = exact_tail_front(p)
    witnesses = None
    src, st = "tail_dp", "tail_tree_dp"
    if with_witnesses:
        if all(x.denominator == 1 for x in p):
            from .tail_exact.witness import integer_tail_witnesses
            witnesses = integer_tail_witnesses(p, front=dict(pts))
            src, st = "integer_tail_Rxc", "tail_tree_dp+rxc_replay"
        else:
            from .tail_exact.tail_dp import real_tail_witnesses
            witnesses = real_tail_witnesses(p)
            src, st = "real_tail_canonical", "tail_tree_dp+canonical_replay"
    out = []
    for d, s in pts:
        w = witnesses[F(d)]["rows"] if witnesses is not None else None
        out.append(FrontPoint(D=F(d), size=s, certified=True, source=src,
                              status=st, witness=w))
    return out


# --------------------------------------------------------------- item 6

def _lower_int(rec) -> int | None:
    """ceil of the verified LP lower bound carried by an oracle record."""
    lower = rec.get("lower") or {}
    value = lower.get("value")
    if value is None or math.isinf(value):
        return None
    return ceil_fraction(F(value))


def _oracle_point(p, d, rec, exact: bool) -> FrontPoint:
    status = rec["status"]
    if status in _CERTIFIED_STATUSES:
        source = "fallback" if "fallback" in status else "lp_certified"
        return FrontPoint(D=d, size=rec["cost"], certified=True,
                          source=source, status=status,
                          witness=tuple(rec["rows"]) if rec["rows"] else None)
    if status == "infeasible":
        return FrontPoint(D=d, size=None, certified=True,
                          source="residual_rejected", status=status)
    # open (fallback disabled) or timeout: keep the certified bracket
    # ceil(L) <= s(D) <= U with the incumbent witness when one exists
    has_witness = rec.get("rows") is not None and \
        rec.get("cost") is not None and math.isfinite(rec["cost"])
    return FrontPoint(D=d, size=None, certified=False, source="open",
                      status=status,
                      witness=tuple(rec["rows"]) if has_witness else None,
                      lower=_lower_int(rec),
                      upper=int(rec["cost"]) if has_witness else None)


def _closure_upper(spec, d, a):
    """Pruning-closure witness for delay d as a verified (cost, rows) upper.

    Accepts a critical Spectrum (witness() returns rows) or a
    BitsetSpectrum (witness() returns a bracket tree; the pruning-closure
    rows are built from it).  The candidate is accepted only if the exact
    replay attains delay d.
    """
    try:
        if hasattr(spec, "table"):
            from .spectrum.bitset_dp import pruning_closure_rows
            rows = pruning_closure_rows(spec.n, spec.witness(d))
        else:
            rows = spec.witness(d)
        cost, outputs, _ = evaluate_rows(list(rows), a)
        if max(outputs) != d:
            return None
        return cost, rows
    except (ValueError, RuntimeError, AssertionError):
        return None


def _classic_seed(p, d, n):
    """Cheapest classic network (replayed on p) that fits depth d.

    Returns (cost, rows) or None.  Classic constructions are independent
    of arrivals in structure; the replay on the actual profile both checks
    the depth budget and prices the network in the front's size metric.
    """
    from .constructors.classic import brent_kung, kogge_stone, ripple, \
        sklansky
    best = None
    for make in (brent_kung, sklansky, kogge_stone, ripple):
        rows = make(n)
        try:
            cost, outputs, _ = evaluate_rows(rows, p)
        except ValueError:
            continue
        if max(outputs) <= d and (best is None or cost < best[0]):
            best = (cost, tuple(rows))
    return best


def _collapse_if_degenerate(pt: FrontPoint) -> FrontPoint:
    """lower == upper closes the point even when the search timed out:
    ceil(L) <= s(D) <= U with U == ceil(L) pins s(D) exactly."""
    if not pt.certified and pt.lower is not None \
            and pt.upper is not None and pt.upper == pt.lower:
        return FrontPoint(D=pt.D, size=pt.upper, certified=True,
                          source="lp_certified",
                          status="certified_without_search",
                          witness=pt.witness, lower=pt.lower,
                          upper=pt.upper)
    return pt


def build_exact_front(a, use_fallback: bool = True,
                      max_denominator: int = 10 ** 6,
                      timeout_s: float = None,
                      certify: bool = True,
                      lin_max_calls: int = 3_000_000,
                      allow_oracle: bool = False,
                      with_witnesses: bool = False,
                      trust_lin: bool = True) -> Front:
    """Full certified exact front: simple cases + general algorithm.

    timeout_s is a SOFT per-point wall-clock limit covering the exact-LP
    stage and the complete fallback search (one LP solve is atomic and
    may overshoot it).  A point that cannot be certified in time stays
    open with its certified bracket: lower = ceil(LP bound) -- the exact
    bound when that stage finished, otherwise the (weaker but sound)
    budget bound -- and upper = incumbent witness when one exists.

    certify=False (engineer mode): exact-Lin values in the deficiency
    band are accepted as UNCERTIFIED estimates (certified=False,
    source="lin_dp_exact_estimate" for integer / "lin_real_exact_estimate"
    for rational profiles) without LP/search; the lattice and the
    integer-tail DP stay certified (proven).

    INTEGER certified path (default): no LP anywhere.  Deficiency points
    are answered by the Lin BUDGET optimum -- PROVEN deficiency identity:
    for integer profiles the exact front coincides with the budget front
    throughout the deficiency band, so Lin's budget-optimality theorem
    gives the exact value (source="lin_dp_trusted", replay-guarded).
    A capped/replay-failed point stays open (source="lin_capped") unless
    allow_oracle=True switches it to the LP oracle.  Rational certified
    fronts always use the oracle (no theorem applies there).

    trust_lin=False disables the proven integer fast path (every
    deficiency point is certified by the LP oracle instead) -- the
    general-method baseline for comparisons.

    lin_max_calls: state budget of the Lin constructor (default 3M --
    measured sufficient at N<=128, where the old 300k cap fired on 4
    of 15 deficiency points; a hard point costs ~6-36s and <=300MB).

    with_witnesses=True: integer tail points additionally carry the
    R(x,c) network of the proven family (source="integer_tail_Rxc",
    replay-verified, sizes checked against the tree DP); the lattice and
    the Lin points already carry theirs.  Rational tails keep
    witness=None (real-tail network recovery is the open piece).
    """
    from .charge_lp.exact_front import certified_point
    from .constructors.real_lin import lin_candidate
    from .constructors.witness_dp import r0_witness

    p = tuple(F(x) for x in a)
    integer = all(x.denominator == 1 for x in p)
    if integer:
        # integer fast path: classify derives the spectrum as the full
        # natural interval [d_min, d_max] -- the ~1 min critical DP at
        # N=64 is skipped; closure witnesses come from Lin candidates
        spec = None
        zm = classify(p)
    else:
        from .spectrum.bitset_dp import BitsetSpectrum
        spec = BitsetSpectrum(p, keep_prefixes=True)
        zm = classify(p, spec=spec)
    points: list[FrontPoint] = []
    points.extend(equality_front(p))
    points.extend(tail_front(p, with_witnesses=with_witnesses))
    covered = {pt.D for pt in points}
    rejected = 0
    # The exact front is NOT monotone (the tail zigzags even in the
    # deficiency band), so no monotonicity cut is sound here.  What IS
    # sound: s_<= is monotone, and every exact witness at d <= D is
    # budget-feasible at D.  Carrying the best such witness ascending
    # therefore gives the budget LP stage of every later point a valid
    # early-exit target (the exact stages are untouched).
    carried = None            # (cost, rows), budget-feasible at later D
    for d in zm.delays:
        if d in covered:
            continue
        _pt0 = time.perf_counter()
        _pt_from = len(points)

        def _stamp():
            for _q in points[_pt_from:]:
                _q.wall_s = time.perf_counter() - _pt0
        if zm.labels.get(d) == "intermediate":
            # r=0 fast path: a canonical size-C witness (C = ceil(f-D))
            # certifies the point by the proven Snir-type lower bound
            # s_=(D) >= f - D_j = C plus replay; no LP / search needed.
            # A miss is not a proof of r >= 1 -- the point then falls
            # through to the general algorithm below.
            w = r0_witness(p, d)
            if w is not None:
                rows, c_val = w
                points.append(FrontPoint(
                    D=d, size=c_val, certified=True,
                    source="tree_r0_witness",
                    status="snir_lower_bound+canonical_replay",
                    witness=tuple(rows)))
                if carried is None or c_val < carried[0]:
                    carried = (c_val, rows)
                _stamp()
                continue
        upper = _closure_upper(spec, d, p) if spec is not None else None
        if integer or not certify:
            if integer and certify and trust_lin:
                # PROVEN deficiency identity: for integer profiles the
                # exact front coincides with the budget front throughout
                # the deficiency band, so only the BUDGET Lin query is
                # needed -- Lin's theorem + the identity, replay-guarded.
                # The expensive exact-Lin query is skipped entirely.
                b = lin_candidate(p, d, exact=False,
                                  max_calls=lin_max_calls,
                                  upper=carried[0] if carried else None)
                if b is not None:
                    cost, outputs, _ = evaluate_rows(list(b[1]), p)
                    if cost == b[0] and max(outputs) <= d:
                        points.append(FrontPoint(
                            D=d, size=b[0], certified=True,
                            source="lin_dp_trusted",
                            status="lin_theorem+deficiency_exact_eq_budget",
                            witness=tuple(b[1])))
                        if carried is None or b[0] < carried[0]:
                            carried = (b[0], b[1])
                        _stamp()
                        continue
            else:
                # rational engineer mode (and integer engineer mode):
                # exact-Lin as an uncertified candidate / upper witness
                lin = lin_candidate(p, d, exact=True,
                                    max_calls=lin_max_calls)
                if lin is not None and (upper is None
                                        or lin[0] < upper[0]):
                    upper = lin
                if not certify and lin is not None:
                    cost, outputs, _ = evaluate_rows(list(lin[1]), p)
                    if cost == lin[0] and max(outputs) == d:
                        # engineer mode: uncertified exact-Lin estimate
                        src = ("lin_dp_exact_estimate" if integer
                               else "lin_real_exact_estimate")
                        points.append(FrontPoint(
                            D=d, size=lin[0], certified=False,
                            source=src,
                            status="uncertified_constructor",
                            witness=tuple(lin[1])))
                        if carried is None or lin[0] < carried[0]:
                            carried = (lin[0], lin[1])
                        _stamp()
                        continue
        if integer and certify and not allow_oracle:
            # capped (or replay-failed) deficiency point: stay open
            points.append(FrontPoint(D=d, size=None, certified=False,
                                     source="lin_capped",
                                     status="constructor_capped"))
            for _q in points[_pt_from:]:
                _q.wall_s = time.perf_counter() - _pt0
            continue
        budget_target = carried[0] if carried is not None else None
        rec = certified_point(p, d, upper=upper, budget_target=budget_target,
                              use_fallback=use_fallback,
                              max_denominator=max_denominator,
                              timeout_s=timeout_s)
        pt = _collapse_if_degenerate(_oracle_point(p, d, rec, exact=True))
        if pt.source == "residual_rejected":
            rejected += 1
            _stamp()
            continue
        points.append(pt)
        if rec.get("rows") is not None and rec.get("cost") is not None \
                and math.isfinite(rec["cost"]):
            if carried is None or rec["cost"] < carried[0]:
                carried = (rec["cost"], rec["rows"])
        for _q in points[_pt_from:]:
            _q.wall_s = time.perf_counter() - _pt0
    # unresolved C_crit candidates outside C_last: resolve or report
    for d in zm.residual:
        rec = certified_point(p, d, use_fallback=use_fallback,
                              max_denominator=max_denominator,
                              timeout_s=timeout_s)
        pt = _collapse_if_degenerate(_oracle_point(p, d, rec, exact=True))
        if pt.source == "residual_rejected":
            rejected += 1
        else:
            points.append(pt)
    points.sort(key=lambda pt: pt.D)
    for pt in points:
        pt.mode = "exact"
    return Front(profile=p, kind="exact", points=points,
                 thresholds=_thresholds_dict(p),
                 info={"residual_rejected": rejected,
                       "residual_total": len(zm.residual)})


def _close_one_cell(p, pt: FrontPoint, exact: bool,
                    timeout_s: float | None) -> FrontPoint | None:
    """One-cell-gap protocol: U = ceil(L) + 1, window search at K = ceil(L).

    Uses close_one_cell_gap with the directed tree-enumeration fallback
    restricted to sizes [K, U): ``found`` gives a size-optimal witness,
    full exhaustion proves the incumbent optimal.  Returns the certified
    FrontPoint, or None when the gap is not one cell or the search timed
    out (caller falls back to the general oracle).
    """
    from .fallback.tree_search import tree_fallback
    from .zones.accelerations import SearchOutcome, close_one_cell_gap

    if pt.lower is None or pt.upper is None or pt.witness is None \
            or pt.upper != pt.lower + 1:
        return None
    K, U = pt.lower, pt.upper

    def search(k: int) -> SearchOutcome:
        rec = tree_fallback(p, pt.D, exact=exact, upper=(U, pt.witness),
                            c_lo=k, timeout_s=timeout_s)
        if not rec["complete"]:
            return SearchOutcome("timeout")
        if rec["rows"] is not None and rec["cost"] <= k:
            return SearchOutcome("found",
                                 candidate=(rec["cost"], tuple(rec["rows"])))
        return SearchOutcome("exhausted")

    res = close_one_cell_gap(p, pt.D, exact, F(K), (U, pt.witness), search)
    if res["status"] != "size_optimal":
        return None
    return FrontPoint(D=pt.D, size=res["cost"], certified=True,
                      source="fallback", status=res["certificate"],
                      witness=tuple(res["witness"]["rows"]),
                      lower=pt.lower, upper=pt.upper)


def refine_front(front: Front, timeout_s: float | None = None,
                 max_denominator: int = 10 ** 6) -> tuple[Front, int]:
    """Re-attempt only the unproved points of a front.

    Each open point is re-queried through the general certified oracle
    with the given per-point time limit.  Upper witnesses are sought
    from the candidate constructors first (budget Lin-DP; for exact
    fronts also the EXPERIMENTAL exact-delay Lin variant, replay-verified
    by construction), then the stored incumbent; one-cell gaps
    (upper = lower + 1) go through the specialized one-cell protocol
    (window tree search at K = lower) before the general oracle.
    Certified points are untouched.  Returns (front, n_newly_certified);
    the front is updated in place and returned for convenience.
    """
    from .charge_lp.exact_front import certified_budget_point, certified_point
    from .constructors.lin_exact import exact_lin_candidate
    from .constructors.real_lin import lin_candidate

    p = front.profile
    exact = front.kind == "exact"
    closed = 0
    for i, pt in enumerate(front.points):
        if pt.certified:
            continue
        try:
            # candidate constructors: better (or first) upper witnesses
            cands = [lin_candidate(p, pt.D, exact=exact)]
            if exact:
                cands.append(exact_lin_candidate(p, pt.D, max_calls=1_000_000))
            for cand in cands:
                if cand is not None and (pt.upper is None
                                         or cand[0] < pt.upper):
                    pt = FrontPoint(D=pt.D, size=None, certified=False,
                                    source=pt.source, status=pt.status,
                                    witness=cand[1], lower=pt.lower,
                                    upper=cand[0])
            if pt.lower is not None and pt.upper is not None \
                    and pt.upper == pt.lower:
                front.points[i] = _collapse_if_degenerate(pt)
                closed += 1
                continue
            resolved = _close_one_cell(p, pt, exact, timeout_s)
            if resolved is not None:
                front.points[i] = resolved
                closed += 1
                continue
            upper = (pt.upper, pt.witness) \
                if pt.witness is not None else None
            if exact:
                rec = certified_point(p, pt.D, upper=upper,
                                      max_denominator=max_denominator,
                                      timeout_s=timeout_s)
            else:
                rec = certified_budget_point(p, pt.D, upper=upper,
                                             max_denominator=max_denominator,
                                             timeout_s=timeout_s)
            new_pt = _oracle_point(p, pt.D, rec, exact=exact)
            front.points[i] = _collapse_if_degenerate(new_pt)
            if front.points[i].certified:
                closed += 1
        except MemoryError:
            # the search space exploded past the host's memory budget:
            # keep the point open with its stored bracket and move on --
            # a lost proof attempt, never a wrong answer
            continue
    for pt in front.points:
        if not pt.mode:
            pt.mode = front.kind
    return front, closed


def build_budget_front(a, use_fallback: bool = True,
                       max_denominator: int = 10 ** 6,
                       timeout_s: float | None = None,
                       trust_lin: bool = True,
                       certify: bool = True,
                       allow_oracle: bool = True,
                       lin_max_calls: int = 3_000_000,
                       with_witnesses: bool = False) -> Front:
    """Budget step function: oracle left of D_eq, formula from D_eq on.

    trust_lin: accept Lin-DP budget values as certified without the
    LP/fallback oracle; the returned rows are replay-verified here as a
    guard against implementation bugs.  For integer profiles this is
    Lin's optimality theorem for integer budget fronts
    (source="lin_dp_trusted").  For rational profiles the budget
    reduction to the integer query (s_a^<=(D) = s_b^<=(H)) sends the
    same request through the integer Lin-DP, so the point is certified
    on identical grounds (source="lin_real_via_int_trusted").  Both
    caveats (P2 optimality of Lin-DP for non-uniform profiles) are the
    same.  Falls back to the oracle whenever the Lin solver caps out
    (returns None).

    certify=False (engineer mode, non-integer profiles only): take the
    real-Lin value as an UNCERTIFIED estimate -- no LP, no fallback.
    The point carries its size but certified=False and
    source="lin_real_estimate"; lattice points stay certified by the
    Snir identity + replay.  Use when a fast plausible value is worth
    more than a proof.

    allow_oracle=False: never switch to the LP oracle.  A deficiency
    point whose constructor capped out (or is absent) is reported as
    size=None, certified=False, source="lin_capped" -- the front stays
    fast and the gap is explicit instead of being silently closed by
    the (slow) oracle.

    with_witnesses=True: attach a replayed network to every point.
    Deficiency points already carry their Lin network; lattice points
    get M_j from the one-cell-deletion chain (D_j <= D < D_{j+1}), and
    the last lattice point (D_ripple) carries the cascade -- the same
    network witnesses every D >= D_ripple with value N-1.  Costs the
    chain construction (~the exact-front lattice time).

    Points are the candidate delays where the budget function is
    evaluated; between consecutive achievable delays the function is
    constant, so the step function is fully described by these points
    (plus value N-1 for every D >= D_ripple).  timeout_s is per point;
    the running incumbent (best budget-feasible network so far) is passed
    as the upper witness of every later query.

    Deficiency-band intermediate points: s_<= is nonincreasing, so a
    band point whose size EQUALS the size of the previous step carries
    no new information (the function is constant across it; the previous
    witness, being shallower, attests it).  Such points are filtered
    from the front by size equality alone -- no extra LP query is
    needed, the neighbor value is already computed.  Equally sized
    consecutive achievable delays are exactly the band's constant
    segments, so the filter loses nothing.
    """
    from .charge_lp.exact_front import certified_budget_point
    from .constructors.real_lin import lin_candidate

    p = tuple(F(x) for x in a)
    integer = all(x.denominator == 1 for x in p)
    n = len(p)
    zm = classify(p)
    points: list[FrontPoint] = []
    incumbent = None            # (cost, rows), replay-verified upstream
    seeded = False              # classic-constructor upper bound applied
    last_size = None            # size of the last kept band step
    for d in zm.delays:
        if d >= zm.d_eq:
            break
        if incumbent is None and not seeded:
            # classic networks (Brent-Kung / Sklansky / Kogge-Stone) are
            # valid budget witnesses at any depth they replay into; the
            # cheapest feasible one seeds the branch-and-bound incumbent
            # so the FIRST deficiency point already carries an upper.
            seeded = True
            incumbent = _classic_seed(p, d, n)
        _pt0 = time.perf_counter()
        _pt_from = len(points)

        def _stamp():
            for _q in points[_pt_from:]:
                _q.wall_s = time.perf_counter() - _pt0
        upper = incumbent
        if integer or not certify or trust_lin:
            # trust_lin also enters for RATIONAL certified fronts: the
            # proven budget reduction sends the query through the
            # integer Lin-DP, so the certified trusted path applies
            lin = lin_candidate(p, d, exact=False, max_calls=lin_max_calls,
                                upper=upper[0] if upper else None)
            if lin is not None and (upper is None or lin[0] < upper[0]):
                upper = lin
            if lin is not None:
                cost, outputs, _ = evaluate_rows(list(lin[1]), p)
                replay_ok = cost == lin[0] and max(outputs) <= d
                if replay_ok and trust_lin and certify:
                    # theorem-backed fast path: no LP, no search.
                    # Integer: Lin budget theorem + replay.  Rational:
                    # the budget reduction to the integer query
                    # (s_a^<=(D) = s_b^<=(H)) routes through the same
                    # integer Lin-DP; replay here is on the original a.
                    if last_size is not None and lin[0] == last_size:
                        # band intermediate point: s_<= constant across
                        # it, the kept previous step attests this budget
                        _stamp()
                        continue
                    if integer:
                        _src, _st = "lin_dp_trusted", "lin_theorem+replay"
                    else:
                        _src = "lin_real_via_int_trusted"
                        _st = "int_reduction+lin_theorem+replay"
                    points.append(FrontPoint(
                        D=d, size=lin[0], certified=True,
                        source=_src,
                        status=_st,
                        witness=tuple(lin[1])))
                    last_size = lin[0]
                    if incumbent is None or lin[0] < incumbent[0]:
                        incumbent = (lin[0], lin[1])
                    _stamp()
                    continue
                if replay_ok and not certify:
                    # engineer mode: uncertified real-Lin estimate
                    if last_size is not None and lin[0] == last_size:
                        _stamp()
                        continue
                    points.append(FrontPoint(
                        D=d, size=lin[0], certified=False,
                        source="lin_real_estimate",
                        status="uncertified_constructor",
                        witness=tuple(lin[1])))
                    last_size = lin[0]
                    if incumbent is None or lin[0] < incumbent[0]:
                        incumbent = (lin[0], lin[1])
                    _stamp()
                    continue
        if not allow_oracle:
            # no LP switch: an uncomputed deficiency point stays open
            # with an explicit capped status
            points.append(FrontPoint(D=d, size=None, certified=False,
                                     source="lin_capped",
                                     status="constructor_capped"))
            for _q in points[_pt_from:]:
                _q.wall_s = time.perf_counter() - _pt0
            continue
        rec = certified_budget_point(p, d, upper=upper,
                                     use_fallback=use_fallback,
                                     max_denominator=max_denominator,
                                     timeout_s=timeout_s)
        pt = _oracle_point(p, d, rec, exact=False)
        if pt.size is not None and pt.size == last_size:
            # band intermediate point (constant s_<= segment), see above
            for _q in points[_pt_from:]:
                _q.wall_s = time.perf_counter() - _pt0
            continue
        points.append(pt)
        if pt.size is not None:
            last_size = pt.size
        if rec.get("rows") is not None and rec.get("cost") is not None \
                and math.isfinite(rec["cost"]):
            if incumbent is None or rec["cost"] < incumbent[0]:
                incumbent = (rec["cost"], rec["rows"])
        for _q in points[_pt_from:]:
            _q.wall_s = time.perf_counter() - _pt0
    chain = []
    if with_witnesses:
        zone_w = th.equality_zone(p, with_witnesses=True)
        chain = zone_w["chain"]
        if len(chain) != len(zm.equality_lattice):
            raise RuntimeError("witness chain does not cover the lattice")
    _lat0 = time.perf_counter()
    _lat_from = len(points)
    for j, d in enumerate(zm.equality_lattice):
        witness = None
        if with_witnesses:
            w = chain[j]
            if w["cost"] != zm.c_max - j or w["delay"] != d:
                raise RuntimeError("chain witness disagrees with the "
                                   "budget lattice point")
            witness = tuple(w["rows"])
        points.append(FrontPoint(D=d, size=zm.c_max - j, certified=True,
                                 source="equality_lattice",
                                 status="budget_zone_formula",
                                 witness=witness))
    if _lat_from < len(points):
        _share = (time.perf_counter() - _lat0) / (len(points) - _lat_from)
        for _q in points[_lat_from:]:
            _q.wall_s = _share
    info = {"budget_at_or_after_d_ripple": n - 1}
    if with_witnesses:
        cascade = chain[-1]
        if cascade["cost"] != n - 1 or cascade["delay"] != zm.d_ripple:
            raise RuntimeError("chain terminal is not the cascade")
        info["witness_at_or_after_d_ripple"] = tuple(cascade["rows"])
    points.sort(key=lambda pt: pt.D)
    for pt in points:
        pt.mode = "budget"
    return Front(profile=p, kind="budget", points=points,
                 thresholds=_thresholds_dict(p), info=info)
