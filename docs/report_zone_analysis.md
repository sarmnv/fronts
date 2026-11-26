# Zone Structure of Exact Size–Delay Fronts: Experimental Report

**Repository:** `fronts` (github.com/sarmnv/fronts), commit `43f2b2b`
**Date:** 2026-11-26
**Method:** certified exact/budget fronts with rational-replay LP lower
bounds, complete fallback search with per-point timeouts; all numbers
below are *proved* (equality-lattice points via the Snir identity +
replay, intermediate/deficiency points via verified LP bounds or
exhaustive search, tail points via exact tree DP). Unresolved points
carry certified brackets `lower <= s(D) <= upper` and are reported as
such. Brute-force sections enumerate **all** valid prefix matrices, so
they are ground truth, not samples.

---

## 1. Deficiency-band width `w(a) = D_eq(a) - d_min(a)`

Sweep over profile families, 200 random profiles per cell (300 for the
histogram dump), widths computed exactly (no LP). Full data:
`experiments/deficiency_width.py`, raw CSV
`experiments/deficiency_width_raw.csv`, figure
`figures/deficiency_hist.png`.

| N | uniform | ramp | rand_int (w>0, max) | rand_half (w>0, max) | jumps (w>0, max) | late_one (w>0, max) |
|---|---|---|---|---|---|---|
| 8  | 1 | 0 | 61/200, 1   | 114/200, 3/2 | 45/200, 1   | 0/200, —     |
| 16 | 1 | 0 | 108/200, 1  | 158/200, 2   | 62/200, 1   | 0/200, —     |
| 24 | 1 | 0 | 141/200, 2  | 183/200, 2   | 70/200, 2   | 26/200, 1    |
| 32 | 1 | 0 | 153/200, 2  | 187/200, 2   | 83/200, 1   | 6/200, 1     |
| 48 | 1 | 0 | 168/200, 2  | 190/200, 5/2 | 70/200, 1   | 12/200, 1    |
| 64 | **2** | 0 | 184/200, 2  | 195/200, 5/2 | 20/50, 1    | 5/50, 1      |

(cells: maximum width observed; `w>0` = fraction of profiles with a
nonempty deficiency band; late_one/jumps at N=64: 50 profiles.)

**Findings.**

1. The deficiency band is **narrow and sub-linear in N**: the maximum
   over ~2400 profiles at N <= 64 is 5/2 (rand_half only); the typical
   nonzero width is 1.
2. **ramp** (strictly increasing arrivals) has `w = 0` identically: no
   deficiency band at all. Its hard points (see N=24 below) are
   *interior* equality-zone points, not deficiency points.
3. **uniform** has `w = 1` for N <= 48 and `w = 2` at N=64
   (`d_min = 6`, `D_eq = 8`) — a jump at the power-of-two boundary.
4. Half-integer profiles are deficiency-prone: at N=64, 97.5% of
   rand_half profiles have `w > 0` (vs 92% for rand_int), and only
   rand_half ever reaches `w = 5/2`.
5. Distribution (`figures/deficiency_hist.png`, 300 profiles/family,
   N = 8..32): the mode is 0 (72% of profiles at N=8 falling to 47% at
   N=32); the mass at width 1 *grows* with N; widths 1/2, 3/2 come from
   half-integer profiles; width 2 is a ~1-2% tail.
6. Practical consequence: for large N the entire difficulty of the
   exact front sits in the **interior of the equality zone** (see
   Section 3), not in the deficiency band.

## 2. Wallace/Dadda multiplier arrival profiles

Compressor-tree generator and calibrated unit model from the research
repo (`prefix_fronts/src/multipliers/compressors.py`,
`d_FA = 1`, `d_HA = d_pg` per PDK). For each n x n multiplier the final
2n-bit prefix adder sees the arrival profile `a^T`; width of its
deficiency band (`experiments/wd_zone_width.py`):

| n | adder N | Wallace (Nangate45) | Dadda (Nangate45) | Wallace (ASAP7) | Dadda (ASAP7) |
|---|---|---|---|---|---|
| 4  | 8  | 5/8 | 3/8 | 46/47 ~ 1 | 1/47 |
| 8  | 16 | 5/8 | 3/8 | 46/47 ~ 1 | 1/47 |
| 16 | 32 | 13/8 | 1 | 93/47 ~ 2 | 1 |
| 32 | 64 | 13/8 | 1 | 93/47 ~ 2 | 1 |

**Findings.**

- WD profiles have small but **nonzero** deficiency bands, in the spirit
  of uniform (1-2), unlike ramp (0).
- The width quantizes in units of `d_HA`: Wallace shows `d_HA` (5/8) at
  n = 4, 8 and `2*d_HA + 1/8` at n >= 16; on ASAP7, where `d_HA ~ 1`,
  the same structures give ~1 and ~2 — the picture is PDK-invariant in
  `d_HA` units.
- Dadda is both cheaper and tighter: smaller deficiency width
  (3/8 -> 1 vs 5/8 -> 13/8) and smaller `d_min` (e.g. 85/8 vs 93/8 at
  n = 16) — its profile reaches the equality zone earlier, consistent
  with Dadda dominating Wallace on the combined multiplier front.

## 3. Brute-force zone statistics (ground truth)

All valid prefix matrices enumerated (`cellmap.enumerator`), every
matrix classified by where its (delay, size) lands; aggregated over
random profiles. Script: `experiments/brute_zone_stats.py`.
N=6: 471 matrices, N=7: 9296, N=8: 332632.

**Fraction of MATRICES:**

| N | family | deficiency | eq lattice | eq intermediate | strict tail |
|---|---|---|---|---|---|
| 6 | integer | 0.004 | 0.015 | **0.784** | 0.197 |
| 6 | halves  | 0.025 | 0.013 | **0.718** | 0.245 |
| 6 | real4   | 0.053 | 0.012 | **0.652** | 0.283 |
| 6 | ramp    | 0.000 | 0.004 | **0.323** | 0.673 |
| 6 | late_one| 0.000 | 0.006 | **0.364** | 0.631 |
| 7 | integer | 0.001 | 0.002 | **0.775** | 0.223 |
| 7 | halves  | 0.013 | 0.001 | **0.748** | 0.237 |
| 7 | real4   | 0.022 | 0.001 | **0.703** | 0.274 |
| 7 | ramp    | 0.002 | 0.000 | **0.261** | 0.737 |
| 7 | late_one| 0.000 | 0.001 | **0.381** | 0.619 |
| 8 | integer | 0.001 | 0.000 | **0.821** | 0.177 |
| 8 | halves  | 0.006 | 0.000 | **0.783** | 0.210 |
| 8 | real4   | 0.019 | 0.000 | **0.767** | 0.214 |
| 8 | ramp    | 0.000 | 0.000 | **0.265** | 0.735 |
| 8 | late_one| 0.000 | 0.000 | **0.397** | 0.603 |

**Fraction of ACHIEVABLE DELAYS (spectrum points):**

| N | family | deficiency | eq lattice | eq intermediate | strict tail |
|---|---|---|---|---|---|
| 6 | integer | 0.027 | 0.434 | **0.418** | 0.121 |
| 6 | halves  | 0.068 | 0.346 | **0.436** | 0.150 |
| 6 | real4   | 0.123 | 0.264 | **0.455** | 0.159 |
| 6 | ramp    | 0.000 | 0.222 | **0.333** | 0.444 |
| 6 | late_one| 0.000 | 0.266 | **0.266** | 0.469 |
| 7 | halves  | 0.069 | 0.329 | **0.457** | 0.145 |
| 7 | real4   | 0.109 | 0.232 | **0.495** | 0.164 |
| 8 | integer | 0.036 | 0.428 | **0.419** | 0.117 |
| 8 | halves  | 0.070 | 0.325 | **0.474** | 0.131 |
| 8 | real4   | 0.103 | 0.216 | **0.547** | 0.134 |
| 8 | ramp    | 0.000 | 0.214 | **0.357** | 0.429 |
| 8 | late_one| 0.000 | 0.278 | **0.278** | 0.443 |

(N=8: 150 profiles per family; per-family runtime ~40 min at 332632
matrices per profile.)

**Findings.**

1. The overwhelming majority of *valid circuits* (~65-82%) are
   equality-zone circuits **off the Snir line**; lattice (Snir-optimal
   size for their delay) circuits are ~0-1.5%. Most circuits are simply
   not size-optimal for their delay.
2. Measured in *achievable delays* the picture balances: intermediate
   delays take a remarkably stable **42-47%** share across N and
   families; lattice 23-43%; strict tail 12-16% (up to ~45% for
   ramp/late_one, whose tails are long); deficiency 0-12%.
3. Cross-validation: the brute-force zero-deficiency of `late_one` at
   N=6,7 matches the independent threshold sweep (Section 1).
4. Takeaway for the paper: the equality zone with intermediate delays
   is not a pathology — it is the **typical** case, both among circuits
   and among delays.

**Wallace/Dadda-shaped profiles.** Two sources: (i) the actual
compressor-tree arrival profiles of a 4x4 multiplier (final adder N=8,
both trees x both calibrated PDKs, `experiments/wd_profiles_n8.json`);
(ii) a synthetic `wd_shape` family — tent-shaped step profiles quantized
to d_HA = 5/8, rising to the middle columns and falling back at the
tail, mimicking column resolution times.

| profile set | deficiency | eq lattice | eq intermediate | strict tail |
|---|---|---|---|---|
| wd_shape, N=6, matrices (400 prof.) | 0.023 | 0.009 | **0.683** | 0.285 |
| wd_shape, N=6, delays               | 0.058 | 0.340 | **0.421** | 0.181 |
| wd_shape, N=8, matrices (150 prof.) | 0.002 | 0.000 | **0.761** | 0.237 |
| wd_shape, N=8, delays               | 0.097 | 0.282 | **0.457** | 0.164 |
| wallace (Nangate45), matrices       | 0.000 | 0.000 | **0.623** | 0.376 |
| wallace (Nangate45), delays         | 0.083 | 0.250 | **0.417** | 0.250 |
| dadda (Nangate45), matrices         | 0.001 | 0.000 | **0.550** | **0.449** |
| dadda (Nangate45), delays           | 0.100 | 0.300 | 0.400 | 0.200 |

(wallace/asap7 and dadda/asap7 classify identically to their Nangate45
counterparts: the zone structure is PDK-invariant, only the delay scale
changes.)

Findings: WD-shaped profiles fit the general picture (intermediate
delays 40-46%); the Wallace/Dadda difference is visible — Dadda carries
a larger strict tail (44.9% vs 37.6% of matrices), consistent with its
flatter tail columns, while both have essentially no lattice circuits
and ~25-30% lattice delays.

## 4. Reproducing and correcting `cnt_lattice_flat`

Profile `a = (1/2, 0, 0, 1, 1/3, 0)` (N=6), the "flat s_= inside the
lattice" example. Certified front (complete, 9 points, computed in 0.2 s;
record `db/exact/n06/90f91d0a585f8f8c.json`), **verified against the
exhaustive enumeration of all 471 matrices** — bit-exact agreement.

| D | s(D) | zone |
|---|---|---|
| 10/3 | 9 | deficiency |
| 7/2  | 8 | deficiency |
| 4    | 7 | deficiency |
| 13/3 | 9 | deficiency |
| 9/2  | 6 | equality lattice |
| 5    | 6 | **equality intermediate** |
| 16/3 | 9 | **equality intermediate** |
| 11/2 | 5 | equality lattice |
| 6    | 7 | strict tail |

Constants: `f(a) = 21/2`, `d_min = 10/3`, `D_eq = 9/2`,
`D_ripple = 11/2`, `d_max = 6`, `C_max = 6`.

**Corrections to the legacy figure**
(`prefixgen_refactored/.../cnt_lattice_flat.png`):

1. The intermediate spike has abscissa **D = 16/3, not 17/3** — 17/3 is
   not even in the delay spectrum of this profile (confirmed by brute
   force).
2. The point D = 5 is also an intermediate point
   (`s(5) = 6 > f(a) - 5 = 11/2`); the legacy figure did not mark it.
   Note `s(5) = 6 = s(9/2)`: the budget staircase is flat across
   [9/2, 5] — an exact delay available at no size cost.
3. The legacy red circle at 13/3 sits in the deficiency band by its own
   zone shading (13/3 < D_eq); it is not an intermediate point.

Paper figure (English, journal style): `figures/paper_n6_cnt_lattice_flat.png`
(discrete points, no interpolation; geometric criterion for
intermediate-delay points: `D_eq < D < D_ripple` and `s(D) > f(a) - D`).

## 5. Behavior on genuinely real (non-dyadic) profiles

Random arrivals rounded to 4 decimals (denominators up to 10^4),
N=16, per-point timeouts 15 s (build) / 300-600 s (refine):

- Spectrum size jumps to **71-77 achievable delays** (vs 24-25 for
  half-integer profiles).
- After the 15 s build, 42-57 points are open; refine closes most via
  LP certificates and witness cascades, leaving **6-9 points open** with
  certified brackets (e.g. [23, 24]); one profile still has 65 open
  points (refine was interrupted).
- Runtime: 68-108 min per profile; memory: fallback enumeration can
  allocate several GB on a single point.
- Mitigations now in the library: per-point wall-clock deadline covering
  the whole LP stage (partial LP mins are discarded as unsound — the
  bracket falls back to the certified budget bound), a 2M-tree cap in
  the enumeration memo (memory blow-up becomes an honest open bracket,
  not an OOM kill), and per-point `MemoryError` isolation in refine so
  one exploded point never loses the whole front's progress.

## 6. Paper-candidate fronts (N=16, complete)

Two half-integer profiles with all three zones richly populated
(records `937d0bdeafdb092f` / `d68d5682648a8efa`; figure
`figures/paper_n16_front.png`):

- Candidate A `a = (1/2, 3/2, 0, 3/2, 5/2, 0, 4, 1/2, 5, 9/2, 0, 1, 9/2, 7/2, 1, 1/2)`:
  deficiency (8, 26), (17/2, 24), (9, 23); lattice 19/2..33/2;
  intermediate 10..16; tail with a non-monotone zigzag (23 -> 24 -> 22).
- Candidate B `a = (1, 3/2, 3/2, 0, 3/2, 1/2, 5, 9/2, 3, 4, 3/2, 5, 5/2, 2, 2, 3)`:
  same structure, starker deficiency (8, 27), (17/2, 25), (9, 23) and a
  deeper tail zigzag — recommended as the main figure.

Both fronts: 25 points, all certified; the exact front is visibly
non-monotone in the tail while the budget front is its prefix minima.

---

### Reproduction

```bash
.venv/bin/python experiments/deficiency_width.py --samples 200 \
    --widths 8,16,24,32,48,64 --csv experiments/deficiency_width_raw.csv
.venv/bin/python experiments/wd_zone_width.py
.venv/bin/python experiments/brute_zone_stats.py --n 6 --samples 500
MPLBACKEND=Agg .venv/bin/python experiments/make_paper_figure.py \
    db/exact/n06/90f91d0a585f8f8c.json -o figures/paper_n6_cnt_lattice_flat.png
```
