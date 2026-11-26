#!/usr/bin/env python3
"""Paper-style figure of a stored exact front (English).

Mirrors the reference layout (exact s(D) as a connected polyline with
markers, budget s_<= (D) as an orange step function, red circles on the
intermediate equality-zone points, colored zone backgrounds, f(a) - D
dashed), rendering straight from a db record -- no recomputation.

    MPLBACKEND=Agg .venv/bin/python experiments/make_paper_figure.py \
        db/exact/n16/f942e39096d91867.json -o figures/paper_n16_front.png
"""
from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _load(path):
    data = json.loads(Path(path).read_text())
    pts = sorted(
        ((Fraction(p["D"]), p["size"], p["source"]) for p in data["points"]
         if p["size"] is not None),
        key=lambda t: t[0],
    )
    th = {k: Fraction(v) for k, v in data["thresholds"].items()}
    profile = [Fraction(x) for x in data["profile"]]
    return pts, th, profile


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("record")
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args()

    pts, th, profile = _load(args.record)
    n = len(profile)
    d_min, d_eq, d_ripple, d_max, f = (th["d_min"], th["d_eq"],
                                       th["d_ripple"], th["d_max"], th["f"])
    xs = [float(d) for d, _, _ in pts]
    ys = [s for _, s, _ in pts]
    x_right = float(d_max) + 0.15

    fig, ax = plt.subplots(figsize=(10.2, 7.4), dpi=165)

    # zone backgrounds
    ax.axvspan(float(d_min), float(d_eq), color="#f4c7c3", alpha=0.45,
               zorder=0)
    ax.axvspan(float(d_eq), float(d_ripple), color="#d9ead3", alpha=0.5,
               zorder=0)
    ax.axvspan(float(d_ripple), float(d_max), color="#e6d5ec", alpha=0.45,
               zorder=0)
    # zone labels
    ax.text((float(d_min) + float(d_eq)) / 2, 0.06, "deficiency band",
            ha="center", va="bottom", fontsize=15, weight="bold",
            color="#a34d4d", transform=ax.get_xaxis_transform())
    ax.text((float(d_eq) + float(d_ripple)) / 2, 0.06, "equality zone",
            ha="center", va="bottom", fontsize=15, weight="bold",
            color="#2c7a2c", transform=ax.get_xaxis_transform())
    ax.text((float(d_ripple) + float(d_max)) / 2, 0.06, "tail",
            ha="center", va="bottom", fontsize=15, weight="bold",
            color="#7a3fa3", transform=ax.get_xaxis_transform())
    ax.axvline(float(d_ripple), color="green", linestyle=":", linewidth=1.6,
               alpha=0.7)
    ax.axvline(float(d_eq), color="gray", linestyle=":", linewidth=1.4,
               alpha=0.7)
    for x, text in [(float(d_min), r"$D_{\min}(a)$"),
                    (float(d_eq), r"$D_{\mathrm{eq}}(a)$"),
                    (float(d_ripple), r"$D_{\mathrm{ripple}}(a)$"),
                    (float(d_max), r"$D_{\max}(a)$")]:
        ax.text(x, 1.015, text, ha="center", va="bottom", fontsize=14,
                color="dimgray", transform=ax.get_xaxis_transform())

    # Snir line f(a) - D on [d_min, d_ripple]
    lx = [float(d_min), float(d_ripple)]
    ax.plot(lx, [float(f) - x for x in lx], color="gray",
            linestyle="--", linewidth=1.6, label=r"$f(a) - D$", zorder=2)

    # budget step function: prefix minima of the exact sizes
    steps_x, steps_y = [], []
    best = None
    for d, s, _ in pts:
        d = float(d)
        if best is None:
            steps_x += [d, d]
            steps_y += [s, s]
            best = s
        elif s < best:
            steps_x += [d, d]
            steps_y += [best, s]
            best = s
        else:
            steps_x.append(d)
            steps_y.append(best)
    steps_x += [x_right]
    steps_y += [best]
    ax.plot(steps_x, steps_y, color="#f5a623", linewidth=2.6,
            label=r"$s_{\leq}(D)$", zorder=3)

    # exact front: discrete points, deliberately NOT connected --
    # the exact-delay front is a function on the delay spectrum only;
    # a polyline would wrongly suggest interpolation between delays
    ax.plot(xs, ys, "o", color="#2f6fd6", markersize=9,
            label=r"$s(D)$", zorder=5)

    # intermediate-delay points: geometric definition -- strictly inside
    # the equality zone and strictly above the Snir line c = f(a) - D
    # (independent of HOW each point was certified)
    inter = [(float(d), s) for d, s, src in pts
             if d_eq < d < d_ripple and Fraction(s) > f - d]
    if inter:
        ax.plot([x for x, _ in inter], [y for _, y in inter], "o",
                markersize=13, markerfacecolor="none", markeredgecolor="red",
                markeredgewidth=2.2, label="intermediate-delay points", zorder=6)

    # title / axes
    # no title: duplicated by the figure caption in the paper
    ax.set_xlabel("$D$", fontsize=16)
    ax.set_ylabel("number of cells", fontsize=16)
    ax.tick_params(labelsize=13)
    ax.set_xlim(float(d_min) - 0.15, x_right)
    y_lo = min(ys + steps_y) - 1.0
    y_hi = max(ys + steps_y) + 1.6
    ax.set_ylim(y_lo, y_hi)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=13, loc="upper center", framealpha=0.95,
              ncol=4, columnspacing=1.2, handlelength=1.6)
    fig.tight_layout()
    fig.savefig(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
