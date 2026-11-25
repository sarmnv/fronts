#!/usr/bin/env python3
"""Histogram of deficiency-zone widths from deficiency_width.py --csv.

One panel per N: fraction of sampled profiles at each width value,
stacked by profile family.  Deterministic families (uniform, ramp) are
shown as markers since they contribute a single profile each.

    MPLBACKEND=Agg .venv/bin/python experiments/deficiency_hist.py \
        experiments/deficiency_width_raw.csv -o figures/deficiency_hist.png
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from fractions import Fraction

import matplotlib
import matplotlib.pyplot as plt

FAMILY_ORDER = ["rand_int", "rand_half", "jumps", "late_one"]
FAMILY_COLOR = {
    "rand_int": "#4c9bd6",
    "rand_half": "#e2856b",
    "jumps": "#7db87d",
    "late_one": "#b39ddb",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args()

    # data[n][family] -> Counter of widths; deterministic kept aside
    data = defaultdict(lambda: defaultdict(Counter))
    det = defaultdict(dict)
    with open(args.csv) as fh:
        for row in csv.DictReader(fh):
            n, fam, w = int(row["n"]), row["family"], Fraction(row["w"])
            if fam in ("uniform", "ramp"):
                det[n][fam] = w
            else:
                data[n][fam][w] += 1

    ns = sorted(data)
    fig, axes = plt.subplots(1, len(ns), figsize=(4.2 * len(ns), 4.6),
                             sharey=True)
    if len(ns) == 1:
        axes = [axes]
    for ax, n in zip(axes, ns):
        widths = sorted({w for fam in data[n] for w in data[n][fam]})
        total = sum(sum(c.values()) for c in data[n].values())
        bottoms = [0.0] * len(widths)
        for fam in FAMILY_ORDER:
            if fam not in data[n]:
                continue
            cnt = data[n][fam]
            n_fam = sum(cnt.values())
            fracs = [cnt.get(w, 0) / total for w in widths]
            ax.bar([float(w) for w in widths], fracs,
                   bottom=bottoms, width=0.32,
                   color=FAMILY_COLOR[fam],
                   label=f"{fam} (max {max(cnt) if cnt else 0})")
            bottoms = [b + f for b, f in zip(bottoms, fracs)]
        ax.set_title(f"N = {n}")
        ax.set_xlabel("deficiency width  $D_{eq} - d_{min}$")
        ax.set_xticks([float(w) for w in widths])
        ax.set_xticklabels([str(w) for w in widths])
        ax.grid(axis="y", alpha=0.3)
        for fam, w in det.get(n, {}).items():
            ax.axvline(float(w), ls=":", lw=1,
                       color="k" if fam == "uniform" else "gray")
            ax.text(float(w), ax.get_ylim()[1] * 0.97, f" {fam}",
                    rotation=90, va="top", fontsize=8, color="0.3")
    axes[0].set_ylabel("fraction of profiles")
    axes[-1].legend(fontsize=8, loc="upper right")
    fig.suptitle("Deficiency-zone width distribution "
                 "(random families pooled per panel)", y=0.98)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(args.out)


if __name__ == "__main__":
    main()
