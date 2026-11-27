"""Figure: rounded fronts AFTER mapping, in original area-delay axes.

For each Wallace/Dadda profile: the original certified exact front
(filled dots), its budget front (prefix minima, dashed step), and the
mapped points -- every optimal network of each rounding variant
re-evaluated under the original profile (same size, achieved delay D).
All mapped points lie on the original exact front (delta_exact = 0), so
each open marker rings the black dot it covers; markers NOT on a black
dot would mean a mapping loss -- none are expected.

    MPLBACKEND=Agg .venv/bin/python experiments/rounding/plot_mapped.py
"""
from __future__ import annotations

import csv
import json
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
OUT = HERE / "out"
PROFILES = ["wallace_nangate45", "wallace_asap7",
            "dadda_nangate45", "dadda_asap7"]
NICE = {"wallace_nangate45": "Wallace, Nangate45",
        "wallace_asap7": "Wallace, ASAP7",
        "dadda_nangate45": "Dadda, Nangate45",
        "dadda_asap7": "Dadda, ASAP7"}
STYLES = {"ceil": dict(marker="^", s=90, facecolors="none",
                       edgecolors="tab:red", label=r"$\lceil a\rceil$ mapped"),
          "floor": dict(marker="v", s=90, facecolors="none",
                        edgecolors="tab:blue",
                        label=r"$\lfloor a\rfloor$ mapped"),
          "nearest": dict(marker="s", s=70, facecolors="none",
                          edgecolors="tab:green",
                          label="round($a$) mapped")}


def main() -> None:
    rows = list(csv.DictReader((OUT / "map_regret.csv").open()))
    for name in PROFILES:
        front = json.loads((OUT / f"fronts_{name}.json").read_text())
        pts = [(Fraction(p["D"]), p["size"])
               for p in front["fronts"]["original"]["points"]
               if p["size"] is not None]
        pts.sort()
        budget, best = [], float("inf")
        for d, s in pts:
            best = min(best, s)
            budget.append((d, best))

        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        # budget front: step over [d, d_next)
        xs, ys = [], []
        for i, (d, b) in enumerate(budget):
            xs += [float(d), float(budget[i + 1][0]) if i + 1 < len(budget)
                   else float(d) + 0.5]
            ys += [b, b]
        ax.plot(xs, ys, color="gray", linestyle=(0, (4, 3)), linewidth=1.1,
                zorder=1, label="budget front of $a$")
        ax.scatter([float(d) for d, _ in pts], [s for _, s in pts],
                   marker="o", s=46, c="black", zorder=2,
                   label="exact front of $a$")
        for tag, st in STYLES.items():
            seen = {(Fraction(r["D_mapped"]), int(r["size"]))
                    for r in rows
                    if r["profile"] == name and r["variant"] == tag}
            ax.scatter([float(d) for d, _ in seen], [s for _, s in seen],
                       linewidths=1.5, zorder=3, **st)
        ax.set_xlabel("delay $D$ (original profile)")
        ax.set_ylabel("size $s$")
        ax.set_title(NICE[name], fontsize=11)
        ax.legend(frameon=False, loc="upper right")
        ax.grid(alpha=0.25, linewidth=0.5)
        fig.tight_layout()
        fig.savefig(OUT / f"mapped_{name}.png", dpi=200)
        plt.close(fig)
        print("wrote", OUT / f"mapped_{name}.png")


if __name__ == "__main__":
    main()
