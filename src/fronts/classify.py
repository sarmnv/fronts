"""Achievable delays and zone markup (TODO items 2-3).

``achievable_delays`` returns the certified spectrum D(a) = C_last(a):
the union of critical spectra of the full-width intervals [0, N-1]
(every element is attainable by a pruning-closure network).  The outer
bracket C_crit(a) may contain extra candidates; they are reported as
``residual`` and are NOT claimed achievable unless resolved by search.

``classify`` marks every achievable delay with its zone:

- ``"deficiency"``  -- D < D_eq (Snir bound not attained);
- ``"equality"``    -- D on the equality lattice D_eq + j, 0 <= j <= K;
- ``"intermediate"``-- D_eq < D <= D_ripple but not on the lattice;
- ``"tail"``        -- D > D_ripple (strict tail).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

from .cellmap.model import F
from .spectrum.critical_dp import Spectrum
from . import thresholds as th


@dataclass
class ZoneMap:
    profile: tuple[Fraction, ...]
    d_min: Fraction
    d_eq: Fraction
    d_ripple: Fraction
    d_max: Fraction
    c_max: int
    f: Fraction
    delays: list[Fraction]
    labels: dict[Fraction, str]
    residual: list[Fraction] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        """True when the outer bracket adds no unresolved candidates."""
        return not self.residual

    @property
    def equality_lattice(self) -> list[Fraction]:
        """Equality-lattice points D_j = D_eq + j, j = 0..K."""
        k = self.c_max - (len(self.profile) - 1)
        return [self.d_eq + j for j in range(k + 1)]

    def of_zone(self, zone: str) -> list[Fraction]:
        return [d for d in self.delays if self.labels[d] == zone]


def _from_bitset(spec) -> tuple[list[Fraction], list[Fraction]]:
    """(C_last, residual) from a BitsetSpectrum, plus .crit_spectrum."""
    n = spec.n
    c_last = sorted(spec._levels(spec.table[(0, n - 1)]))
    crit = set()
    for y in range(n):
        crit |= spec._levels(spec.table[(0, y)])
    # mirror the critical Spectrum semantics: the outer bracket
    # excludes levels below d_min (they are not claimed achievable)
    crit = sorted(d for d in crit if d >= spec.d_min)
    spec.crit_spectrum = crit
    c_last_set = set(c_last)
    residual = [d for d in crit if d not in c_last_set]
    return c_last, residual


def _spectrum_sets(a, spec=None
                   ) -> tuple[object, list[Fraction], list[Fraction]]:
    """(spec, C_last sorted, residual = C_crit \\ C_last sorted).

    Default spec: the bitset word-RAM DP (spectrum.bitset_dp) -- 60x
    faster than the critical-spectrum implementation at N=64 with the
    same sets.  An explicit critical Spectrum is still accepted (has .C).
    Semantics note: a bitset object's ``.spectrum`` is C_last (full-width
    prefix levels); the outer bracket C_crit is attached as
    ``.crit_spectrum``.
    """
    if spec is None:
        from .spectrum.bitset_dp import BitsetSpectrum
        spec = BitsetSpectrum(a, keep_prefixes=True)
    if not hasattr(spec, "C"):
        c_last, residual = _from_bitset(spec)
        return spec, c_last, residual
    n = spec.n
    c_last = sorted({d for v in range(n) for d in spec.C[v][0][n - 1]})
    c_last_set = set(c_last)
    residual = [d for d in spec.spectrum if d not in c_last_set]
    return spec, c_last, residual


def achievable_delays(a, *, return_residual: bool = False):
    """Certified achievable delays D(a), sorted ascending.

    With return_residual=True returns (delays, residual): residual is the
    list of C_crit candidates not confirmed by C_last (empty in all
    profiles tested so far; nonempty means unresolved, not infeasible).
    """
    _, c_last, residual = _spectrum_sets(tuple(F(x) for x in a))
    if return_residual:
        return c_last, residual
    return c_last


def witness(a, D):
    """A replayed network (rows) attaining delay exactly D."""
    return Spectrum(tuple(F(x) for x in a)).witness(F(D))


def integer_delays(a) -> list[Fraction] | None:
    """Fast-path spectrum for INTEGER profiles, None otherwise.

    PROVEN: for integer profiles every achievable delay is an integer
    and every integer in [d_min, d_max] is achievable.  d_min is the
    cheap scalar DP, d_max a closed formula -- the cubic-in-N-sets
    critical DP is skipped entirely.
    """
    p = tuple(F(x) for x in a)
    if not all(x.denominator == 1 for x in p):
        return None
    return [F(d) for d in range(int(th.d_min(p)), int(th.d_max(p)) + 1)]


def classify(a, method: str = "direct", spec: Spectrum | None = None
             ) -> ZoneMap:
    """Zone markup of the certified spectrum (thresholds + labels).

    spec: optional precomputed Spectrum, shared by the caller to avoid
    paying the (super-polynomial in N) critical DP more than once.
    """
    p = tuple(F(x) for x in a)
    zone = th.equality_zone(p, with_witnesses=False, method=method)
    d_eq, c_max = zone["D_eq"], zone["C_max"]
    f, d_ripple = zone["f"], zone["D_ripple"]
    if spec is None:
        fast = integer_delays(p)
        if fast is not None:
            delays, residual = fast, []
        else:
            _, delays, residual = _spectrum_sets(p)
    else:
        _, delays, residual = _spectrum_sets(p, spec)
    d_min = min(delays) if delays else th.d_min(p)
    d_max = th.d_max(p)
    k = c_max - (len(p) - 1)

    labels: dict[Fraction, str] = {}
    for d in delays:
        if d < d_eq:
            labels[d] = "deficiency"
        elif d > d_ripple:
            labels[d] = "tail"
        else:
            j = d - d_eq
            if j.denominator == 1 and 0 <= j <= k:
                labels[d] = "equality"
            else:
                labels[d] = "intermediate"
    return ZoneMap(profile=p, d_min=d_min, d_eq=d_eq, d_ripple=d_ripple,
                   d_max=d_max, c_max=c_max, f=f, delays=delays,
                   labels=labels, residual=residual)
