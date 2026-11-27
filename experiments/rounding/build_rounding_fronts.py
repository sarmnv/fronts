"""Structural experiment: rounding changes the optimization problem.

For each Wallace/Dadda arrival profile a (N=8 adder of the final prefix
stage) build the certified exact front of

    a itself, ceil(a), floor(a), round-half-up(a)

and overlay them.  Direct coordinate comparison of the fronts is NOT the
final evidence (rounding shifts the achievable-delay scale): the point of
the figures is to show that the problems themselves differ -- shifted
d_min / D_eq / D_ripple, different spectra.  The sound network-level
comparison (re-evaluating rounded-optimal networks on the original
profile) is a separate step.

Outputs under experiments/rounding/out/:
    fronts_<name>.json   -- all four fronts with thresholds
    fronts_<name>.png    -- overlay figure (discrete points, no lines)

    MPLBACKEND=Agg .venv/bin/python experiments/rounding/build_rounding_fronts.py
"""
from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

from fronts.build import build_exact_front
from fronts.cellmap.model import F

HERE = Path(__file__).parent
OUT = HERE / "out"
PROFILES_JSON = HERE.parent / "wd_profiles_n8.json"


def ceil_fr(x: Fraction) -> Fraction:
    return Fraction(-(-x.numerator // x.denominator))


def floor_fr(x: Fraction) -> Fraction:
    return Fraction(x.numerator // x.denominator)


def nearest_fr(x: Fraction) -> Fraction:
    return floor_fr(x + Fraction(1, 2))


def variants(a):
    a = tuple(F(x) for x in a)
    return {
        "original": a,
        "ceil": tuple(ceil_fr(x) for x in a),
        "floor": tuple(floor_fr(x) for x in a),
        "nearest": tuple(nearest_fr(x) for x in a),
    }


def front_to_dict(front) -> dict:
    return {
        "thresholds": front.thresholds,
        "complete": front.complete,
        "points": [
            {"D": str(p.D), "size": p.size, "certified": p.certified,
             "source": p.source,
             "lower": p.lower, "upper": p.upper}
            for p in front.points
        ],
    }


def plot(name: str, fronts: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = {
        "original": dict(marker="o", s=42, c="black",
                         label="original $a$"),
        "ceil": dict(marker="^", s=40, facecolors="none", edgecolors="tab:red",
                     label=r"$\lceil a\rceil$"),
        "floor": dict(marker="v", s=40, facecolors="none",
                      edgecolors="tab:blue", label=r"$\lfloor a\rfloor$"),
        "nearest": dict(marker="s", s=34, facecolors="none",
                        edgecolors="tab:green", label="round($a$)"),
    }
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for tag, front in fronts.items():
        xs = [float(p.D) for p in front.points if p.size is not None]
        ys = [p.size for p in front.points if p.size is not None]
        ax.scatter(xs, ys, **styles[tag], linewidths=1.3, zorder=3)
    ax.set_xlabel("delay $D$")
    ax.set_ylabel("size $s$")
    ax.legend(frameon=False, ncol=4, loc="upper right",
              bbox_to_anchor=(1.0, 1.10))
    ax.grid(alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(OUT / f"fronts_{name.replace('/', '_')}.png", dpi=200)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    profiles = json.loads(PROFILES_JSON.read_text())
    for entry in profiles:
        name = entry["name"]
        a = [F(x) for x in entry["profile"]]
        fronts, dump = {}, {}
        for tag, prof in variants(a).items():
            t0 = __import__("time").monotonic()
            front = build_exact_front(prof)
            dt = __import__("time").monotonic() - t0
            fronts[tag] = front
            dump[tag] = front_to_dict(front)
            th = front.thresholds
            spec = [p.D for p in front.points]
            print(f"{name:22s} {tag:8s} complete={front.complete} "
                  f"pts={len(front.points):3d} "
                  f"d_min={th['d_min']:>6s} D_eq={th['d_eq']:>6s} "
                  f"D_rip={th['d_ripple']:>6s} d_max={th['d_max']:>6s} "
                  f"[{dt:.1f}s]", flush=True)
        # structural comparison: overlap of the achievable spectra
        base = {p.D for p in fronts["original"].points}
        for tag in ("ceil", "floor", "nearest"):
            other = {p.D for p in fronts[tag].points}
            inter = sorted(base & other)
            print(f"{'':22s} {tag:8s} spectrum overlap "
                  f"{len(inter)}/{len(other)}"
                  + (f" first_common={inter[0]}" if inter else ""))
        (OUT / f"fronts_{name.replace('/', '_')}.json").write_text(
            json.dumps({"profile": [str(x) for x in a],
                        "variants": {t: [str(x) for x in p]
                                     for t, p in variants(a).items()},
                        "fronts": dump}, indent=1))
        plot(name, fronts)
    print("outputs in", OUT)


if __name__ == "__main__":
    main()
